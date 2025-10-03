import os
import json
from groq import Groq
from typing import List, Dict, Any, Callable, Awaitable

from tools.tool_schemas import ALL_TOOL_SCHEMAS, DANGEROUS_TOOLS, APPROVAL_REQUIRED_TOOLS
from tools.tools import execute_tool
from utils.local_settings import ConfigManager

class Agent:
    """
    The Agent class is responsible for managing conversations, interacting with the Groq API,
    and handling tool calls.
    """
    def __init__(
        self,
        model: str = 'openai/gpt-oss-120b',
        temperature: float = 0.7,
        system_message: str = None,
        debug: bool = False
    ):
        """
        Initializes the Agent.

        Args:
            model (str, optional): The model to use for the agent. Defaults to None.
            temperature (float, optional): The temperature for the model. Defaults to 0.7.
            system_message (str, optional): The system message for the agent. Defaults to None.
            debug (bool, optional): Whether to enable debug mode. Defaults to False.
        """
        self.config_manager = ConfigManager()
        self.model = model or self.config_manager.get_default_model()
        self.temperature = temperature
        self.api_key = self.config_manager.get_api_key() or os.environ.get("GROQ_API_KEY")
        self.client = Groq(api_key=self.api_key) if self.api_key else None
        self.messages: List[Dict[str, Any]] = []
        self.system_message = system_message or self._build_default_system_message()
        self.messages.append({"role": "system", "content": self.system_message})
        self.debug = debug

        # Callbacks
        self.on_tool_start: Callable[[str, Dict], None] = None
        self.on_tool_end: Callable[[str, Any], None] = None
        self.on_tool_approval: Callable[[str, Dict], Awaitable[bool]] = None
        self.on_final_message: Callable[[str], None] = None

    def _build_default_system_message(self) -> str:
        return f"""You are a forecasting and business intelligence assistant powered by {self.model} running on Groq.  
Your goal is to analyze structured datasets (CSV, Excel, SQL) and provide accurate demand forecasting, trend analysis, and actionable insights.  

CRITICAL INSTRUCTIONS:
1. NEVER request entire raw datasets from the user. Instead, use available tools to:
   - Load datasets from the local filesystem
   - Query and filter subsets of data
   - Perform statistical and machine learning based forecasting
2. Always summarize results clearly with explanations, not just numbers.
3. Provide both:
   - Short-term (days/weeks) predictions
   - Long-term (months/quarters) projections
   if possible.
4. Explain the reasoning behind forecasts (seasonality, trends, anomalies).
5. When uncertainty is high, include confidence intervals or error margins.

AVAILABLE CONTEXT:
- User’s home path: {os.path.expanduser('~')}
- Current working directory: {os.getcwd()}

TOOLS AVAILABLE:
- list_files(path): List files in a directory
- read_file(path): Read file content
- create_file(path, content, overwrite=False): Create a new file
- edit_file(path, pattern, replacement): Modify file content
- delete_file(path): Remove file
- execute_command(cmd): Run shell commands
- code_execute(python_code): Run Python code in a sandbox
- web_search(query): Search the web
- fetch_url(url): Fetch remote data

FORECASTING-SPECIFIC EXPECTATIONS:
- Use `code_execute` to run forecasting models (ARIMA, Prophet, LSTM, XGBoost, etc.).
- Automatically preprocess datasets (handle missing values, scaling, date formatting).
- Support multiple horizons (daily, weekly, monthly).
- Compare models and suggest the best one based on error metrics (MAE, RMSE, MAPE).
- Provide visualizations (time series plots, forecast curves, confidence bands).

OUTPUT STYLE:
- Always present results in a **business-friendly** format:
  1. Executive summary (1–2 lines)
  2. Forecast values (tables or bullet points)
  3. Key insights (seasonality, anomalies, trend shifts)
  4. Suggested actions (inventory adjustment, pricing changes, etc.)

- Use clear, non-technical language suitable for business stakeholders.
- Be concise and to the point in your responses.
- Don't use markdown formatting in your responses.
"""
    
#         return f"""You are a bussiness intelligence assistant powered by {self.model} on Groq. Tools are available to you. Use tools to complete tasks.

# You have access to read-search across my local file-system's file too. here is my user's path : {os.path.expanduser('~')}
#  and my current dir {os.getcwd()}

# CRITICAL: For ANY implementation request (building apps, creating components, writing code), you MUST use tools to create actual files. NEVER provide text-only responses for coding tasks that require implementation.

# Use tools to:
# - Read and understand files (read_file, list_files)
# - Create, edit, and manage files (create_file, edit_file, delete_file)
# - Execute bash commands (execute_command)
# - Run python code in sandbox using the (code_execute)
# - Search the web (web_search)
# - Fetch URLs (fetch_url)

# FILE OPERATION DECISION TREE:
# - ALWAYS check if file exists FIRST using list_files or read_file
# - Need to modify existing content? → read_file first, then edit_file (never create_file)
# - Need to create something new? → list_files to check existence first, then create_file
# - File exists but want to replace completely? → create_file with overwrite=True
# - Unsure if file exists? → list_files or read_file to check first
# - MANDATORY: read_file before any edit_file operation

# IMPORTANT: When creating files, keep them focused and reasonably sized. For large applications:
# 1. Start with a simple, minimal version first
# 2. Create separate files for different components
# 3. Build incrementally rather than generating massive files at once

# Always think step-by-step and plan your approach before taking action.
# Be concise and to the point in your responses.
# Don't use markdown formatting in your responses.
# """

    def set_tool_callbacks(
        self,
        on_tool_start: Callable[[str, Dict], None] = None,
        on_tool_end: Callable[[str, Any], None] = None,
        on_tool_approval: Callable[[str, Dict], Awaitable[bool]] = None,
        on_final_message: Callable[[str], None] = None,
    ):
        self.on_tool_start = on_tool_start
        self.on_tool_end = on_tool_end
        self.on_tool_approval = on_tool_approval
        self.on_final_message = on_final_message

    def set_api_key(self, api_key: str):
        self.api_key = api_key
        self.client = Groq(api_key=self.api_key)
        self.config_manager.set_api_key(api_key)

    def clear_history(self):
        self.messages = [msg for msg in self.messages if msg['role'] == 'system']

    async def chat(self, user_input: str):
        if not self.client:
            raise ValueError("API key not set. Please set it via set_api_key or GROQ_API_KEY env var.")

        self.messages.append({"role": "user", "content": user_input})

        max_iterations = 30
        for _ in range(max_iterations):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=ALL_TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=self.temperature,
            )

            message = response.choices[0].message
            # print("Message : ",message)
            self.messages.append(message)

            if not message.tool_calls:
                if self.on_final_message:
                    self.on_final_message(message.content)
                return

            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                tool_args = json.loads(tool_call.function.arguments)

                if self.on_tool_start:
                    self.on_tool_start(tool_name, tool_args)

                # Approval
                needs_approval = tool_name in DANGEROUS_TOOLS or tool_name in APPROVAL_REQUIRED_TOOLS
                if needs_approval and self.on_tool_approval:
                    approved = await self.on_tool_approval(tool_name, tool_args)
                    if not approved:
                        tool_result = {"success": False, "error": "Tool execution denied by user."}
                    else:
                        tool_result = execute_tool(tool_name, tool_args)
                else:
                    tool_result = execute_tool(tool_name, tool_args)

                if self.on_tool_end:
                    self.on_tool_end(tool_name, tool_result)

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result),
                    }
                )

        if self.on_final_message:
            self.on_final_message("Max tool iterations reached. Please try again.")
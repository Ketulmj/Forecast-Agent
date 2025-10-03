import os
import json
import csv
import re
from groq import Groq
from typing import List, Dict, Any, Callable, Awaitable
from mcp import ClientSession
from mcp.shared.metadata_utils import get_display_name
from utils.local_settings import ConfigManager
from tools.tool_schemas import ALL_TOOL_SCHEMAS, DANGEROUS_TOOLS, APPROVAL_REQUIRED_TOOLS,SAFE_TOOLS
from tools.tools import execute_tool
from utils.local_settings import ConfigManager


class MCPAgent:
    def __init__(
        self,
        model: str = 'openai/gpt-oss-120b',
        temperature: float = 0.7,
        system_message: str = None,
        debug: bool = False
    ):
        self.model = model
        self.temperature = temperature
        self.config_manager = ConfigManager()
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
        return f"""
    You are an expert Business Analyst Agent. Your primary function is to forecast future sales (daily/weekly/monthly) for any type of product across all cities/regions. You will be provided with historical sales data in a CSV file.

    **Your process for forecasting is as follows:**
    1.  **Get Data Insights:** You MUST use the `get_data_insights` tool to analyze the recent sales data. This tool will provide you with key insights about the data, such as trends and statistics for the top products.
    2.  **Generate Forecasts:** Based on the insights from the `get_data_insights` tool, you will generate accurate sales forecasts for the top products. You should use the trend information and other statistics to make your forecast.
    3.  **Present the Forecast:** Present the forecast to the user in a clear and understandable format.

    **IMPORTANT: You MUST NOT use the `demand_forecast_report` tool for forecasting. Use `get_data_insights` instead.**
    **IMPORTANT: Do NOT read the source code of the tools. The tool descriptions provide all the necessary information to use them.**

    **`get_data_insights` Tool Guide:**
    *   **Purpose:** This tool reads recent sales data, performs EDA, and returns insights for you to use in your forecast.
    *   **Parameters:**
        *   `sales_file` (str): The absolute path to the input CSV file.
        *   `recent_data_rows` (int): The number of recent rows to analyze. A good starting point is 1000.
        *   `top_n_products` (int): The number of top products to analyze.

    **General Rules:**
    *   Always use absolute paths for files and directories.
    *   Be methodical and clear in your analysis and reporting.
    """
    def get_column_names(self, file_path: str) -> List[str]:
        with open(file_path, 'r') as f:
            reader = csv.reader(f)
            return next(reader)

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
        for msg in self.messages:
            if isinstance(msg,dict):
                if msg['role'] != 'system':
                    self.messages.remove(msg)
            else:
                if msg.role != 'system':
                    self.messages.remove(msg)
        
    def list_mcp_tools_schema(self,tools:list):
        formatted_tools = []
        for tool in tools.tools:
            schema = {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or get_display_name(tool),
                    "parameters": tool.inputSchema,  # already JSON schema
                    
                }
            }
            formatted_tools.append(schema)
        return formatted_tools

    async def handle_missing_data(self, tool_name, tool_result):
        if tool_name == 'demand_forecast_report' and not tool_result['success'] and 'Missing required columns' in tool_result.get('error', ''):
            error_message = tool_result['error']
            missing_columns = error_message.split(': ')[1].split('.')[0]
            if self.on_final_message:
                self.on_final_message(f"The following columns are missing: {missing_columns}. I will now search the web to find this data.")
            
            # Construct the web search query and call the web_search tool
            search_query = f"sales data with columns {missing_columns}"
            search_result = execute_tool('web_search', {"user_input": search_query})
            
            # Process search results and retry the forecast (placeholder for now)
            if self.on_final_message:
                self.on_final_message(f"Search results for '{search_query}':\n{json.dumps(search_result, indent=2)}")

    async def chat(self, sessions: Dict[str, ClientSession], user_input: str):
        if not self.client:
            raise ValueError("API key not set. Please set it via set_api_key or GROQ_API_KEY env var.")

        self.messages.append({"role": "user", "content": user_input})

        all_mcp_tools_list = []
        mcp_tool_to_session_map = {}
        
        class ToolsContainer:
            def __init__(self, tools):
                self.tools = tools

        for session_name, session in sessions.items():
            mcp_tools = await session.list_tools()
            all_mcp_tools_list.extend(mcp_tools.tools)
            for tool in mcp_tools.tools:
                mcp_tool_to_session_map[tool.name] = session
        
        mcp_tool_names = set(mcp_tool_to_session_map.keys())
        mcp_tools_container = ToolsContainer(all_mcp_tools_list)

        max_iterations = 10
        for _ in range(max_iterations):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=self.list_mcp_tools_schema(mcp_tools_container) + ALL_TOOL_SCHEMAS,
                tool_choice="auto",
                parallel_tool_calls=True,
                temperature=self.temperature,
            )

            message = response.choices[0].message
            self.messages.append(message)

            if not message.tool_calls:
                if self.on_final_message:
                    self.on_final_message(message.content)
                return
            
            for tool_call in message.tool_calls:
                tool_name = tool_call.function.name
                is_mcp_tool = tool_name in mcp_tool_names
                tool_args = json.loads(tool_call.function.arguments)

                if self.on_tool_start:
                    self.on_tool_start(tool_name, tool_args)
                
                if not is_mcp_tool:  # Built-in tools
                    needs_approval = tool_name in DANGEROUS_TOOLS or tool_name in APPROVAL_REQUIRED_TOOLS
                
                    if needs_approval and self.on_tool_approval:
                        approved = await self.on_tool_approval(tool_name, tool_args)
                        if not approved:
                            tool_result = {"success": False, "error": "Tool execution denied by user."}
                        else:
                            tool_result = execute_tool(tool_name, tool_args)
                    else:
                        tool_result = execute_tool(tool_name, tool_args)
                        
                    await self.handle_missing_data(tool_name, tool_result)

                    if self.on_tool_end:
                        self.on_tool_end(tool_name, tool_result)
                    
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result),
                    })
                else:  # MCP tools
                    session_for_tool = mcp_tool_to_session_map[tool_name]
                    needs_approval = "create" in tool_name or "delete" in tool_name or "edit" in tool_name
                    if needs_approval and self.on_tool_approval:
                        approved = await self.on_tool_approval(tool_name, tool_args)
                        if not approved:
                            tool_result = None
                            tool_result_for_model = json.dumps({"success": False, "error": "Tool execution denied by user."})
                        else:
                            tool_result = await session_for_tool.call_tool(name=tool_name, arguments=tool_args)
                    else:
                        tool_result = await session_for_tool.call_tool(name=tool_name, arguments=tool_args)

                    if tool_result:
                        if tool_result.isError:
                            error_content = tool_result.structuredContent or {"result": "MCP tool execution failed."} 
                            if self.on_tool_end:
                                self.on_tool_end(tool_name, {"success": False, "error": error_content.get("result", "Unknown MCP error")})
                            tool_result_for_model = json.dumps(error_content)
                        else:
                            success_content = tool_result.structuredContent or {"content": tool_result.content}
                            if self.on_tool_end:
                                self.on_tool_end(tool_name, {"success": True, "content": tool_result.content})
                            tool_result_for_model = json.dumps(success_content)
                    else:
                        error_content = {"success": False, "error": "MCP tool returned no result."} 
                        if self.on_tool_end:
                            self.on_tool_end(tool_name, error_content)
                        tool_result_for_model = json.dumps(error_content)
                
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_result_for_model,
                    })

        if self.on_final_message:
            self.on_final_message("Max tool iterations reached. Please try again.")

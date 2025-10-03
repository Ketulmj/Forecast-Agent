import asyncio
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from core.cli_mcp import main

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nGoodbye!")
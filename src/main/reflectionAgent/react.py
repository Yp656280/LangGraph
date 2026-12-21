from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import SecretStr
from langchain_tavily import TavilySearch
import os
load_dotenv()


@tool
def triple(num: float) -> float:
    """
    param num: a number to triple
    returns: the triple of the input number
    """
    return float(num) * 3


api_key = os.getenv("AZURE_FOUNDRY_API_KEY")
if not api_key:
    raise ValueError("no api key")

tools = [TavilySearch(max_results=1), triple]

llm = ChatOpenAI(
    model=os.getenv("AZURE_FOUNDRY_MODEL") or "",
    base_url=os.getenv("AZURE_FOUNDRY_ENDPOINT"),
    api_key=SecretStr(api_key),
).bind_tools(tools=tools)

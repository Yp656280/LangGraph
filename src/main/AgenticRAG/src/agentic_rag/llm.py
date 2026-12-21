from pydantic import SecretStr
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("AZURE_FOUNDRY_API_KEY")
if not api_key:
    raise ValueError("no api key")


llm = ChatOpenAI(
    model=os.getenv("AZURE_FOUNDRY_MODEL") or "",
    base_url=os.getenv("AZURE_FOUNDRY_ENDPOINT"),
    api_key=SecretStr(api_key),
)

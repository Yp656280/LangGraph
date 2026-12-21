from pydantic import SecretStr
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
from prompts import rewrite_prompt, generate_answer_prompt
from pydantic import BaseModel, Field, SecretStr


load_dotenv()

api_key = os.getenv("AZURE_FOUNDRY_API_KEY")
if not api_key:
    raise ValueError("no api key")


llm = ChatOpenAI(
    model=os.getenv("AZURE_FOUNDRY_MODEL") or "",
    base_url=os.getenv("AZURE_FOUNDRY_ENDPOINT"),
    api_key=SecretStr(api_key),
)


class FinalAnswer(BaseModel):
    answer:  str = Field(
        description="Final answer after analyzing question and context"
    )


rewrite_chain = rewrite_prompt | llm

generate_answer_chain = generate_answer_prompt | llm.with_structured_output(
    FinalAnswer)

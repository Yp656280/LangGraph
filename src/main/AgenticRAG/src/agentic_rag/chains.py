from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
from typing import Literal
from prompts import rewrite_prompt, generate_answer_prompt, grade_answer_prompt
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


class Output(BaseModel):
    supported: Literal['yes', 'no'] = Field(
        description="Relevance score: 'yes' or 'no'"
    )


rewrite_chain = rewrite_prompt | llm

generate_answer_chain = generate_answer_prompt | llm.with_structured_output(
    FinalAnswer)


grade_answer_chain = grade_answer_prompt | llm.with_structured_output(Output)

from langchain_openai import ChatOpenAI
from typing import Literal
from prompts import rewrite_prompt, generate_answer_prompt, grade_answer_prompt
from pydantic import BaseModel, Field, SecretStr
from llm import llm


class FinalAnswer(BaseModel):
    answer:  str = Field(
        description="Final answer after analyzing question and context"
    )


class Output(BaseModel):
    supported: Literal['yes', 'no'] = Field(
        description="Whether the generated answer is supported by the context"
    )


rewrite_chain = rewrite_prompt | llm

generate_answer_chain = generate_answer_prompt | llm.with_structured_output(
    FinalAnswer)


grade_answer_chain = grade_answer_prompt | llm.with_structured_output(Output)

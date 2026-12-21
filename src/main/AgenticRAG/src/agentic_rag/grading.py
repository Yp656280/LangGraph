from pydantic import BaseModel, Field, SecretStr
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()


class GradeDocuments(BaseModel):
    binary_score:  Literal['yes', 'no'] = Field(
        description="Relevance score: 'yes' or 'no'"
    )


grade_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", """
      You are an expert grader assessing the relevance
of a retrieved document to a user question.

If the document contains information that helps
answer the question, return 'yes'.

Otherwise, return 'no'.

Do not judge whether the document is well-written.
Judge only its relevance to the question.
        """),
        ("human", """
        Retrieved document:

        {document}

        User question:

        {question}
        """)
    ]
)

api_key = os.getenv("AZURE_FOUNDRY_API_KEY")
if not api_key:
    raise ValueError("no api key")


llm = ChatOpenAI(
    model=os.getenv("AZURE_FOUNDRY_MODEL") or "",
    base_url=os.getenv("AZURE_FOUNDRY_ENDPOINT"),
    api_key=SecretStr(api_key),
)

grade_chain = grade_prompt | llm.with_structured_output(GradeDocuments)


if __name__ == "__main__":

    result = grade_chain.invoke({
        "document": """
    Nodes are individual functions that perform
    specific operations in a graph.
    """,
        "question": "What are LangGraph nodes?"
    })

    print(result)
    (result.binary_score)

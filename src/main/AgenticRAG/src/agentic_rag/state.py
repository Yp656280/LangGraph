from typing_extensions import TypedDict
from langchain_core.documents import Document


class State(TypedDict):
    question: str
    documents: list[Document]
    rewrite_count: int
    answer: str
    supported: bool
    generation_count: int

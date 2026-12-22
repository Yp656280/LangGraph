from langchain_core.documents import Document
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
import os
from pydantic import SecretStr
from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]

data_dir = BASE_DIR / "data"


def load_documents():
    documents = []

    for file_path in data_dir.glob('*.md'):
        content = file_path.read_text(encoding='utf-8')
        doc = Document(
            page_content=content,
            metadata={"source": str(file_path)},
        )
        documents.append(doc)
    return documents


def split_documents(documents: list[Document]):
    ids = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200)

    chunks = text_splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        id = Path(chunk.metadata['source']).stem
        ids.append(f"{id}_{index}")

    return ids, chunks


def load_vector_store():

    api_key = os.getenv("AZURE_FOUNDRY_API_KEY")

    if not api_key:
        raise ValueError("no api key")

    embeddings = OpenAIEmbeddings(
        model=os.getenv("AZURE_FOUNDRY_EMBEDDING_MODEL") or "",
        base_url=os.getenv("AZURE_FOUNDRY_ENDPOINT"),
        api_key=SecretStr(api_key)
    )

    vector_store = Chroma(
        collection_name='sample_data',
        embedding_function=embeddings,
        persist_directory=str(BASE_DIR / "chroma")
    )

    return vector_store


def ingest_documents():
    documents = load_documents()
    ids, chunks = split_documents(documents)

    if not documents:
        raise ValueError("No documents found")
    vector_store = load_vector_store()

    vector_store.add_documents(documents=chunks, ids=ids)


if __name__ == "__main__":

    vector_store = ingest_documents()

    results = vector_store.similarity_search(
        "What is LangGraph?",
        k=2
    )

    # for result in results:
    #     print(result.page_content)
    #     print(result.metadata)

from langchain_chroma import Chroma


def create_retriever(vector_store: Chroma):
    # Your implementation
    retriever = vector_store.as_retriever(
        search_type='similarity',
        search_kwargs={"k": 3}
    )

    return retriever

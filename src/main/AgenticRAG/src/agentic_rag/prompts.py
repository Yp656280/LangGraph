from langchain_core.prompts import ChatPromptTemplate
generate_answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an assistant answering questions using retrieved documents.

        Rules:
        - Answer using only the provided context.
        - Do not use outside knowledge.
        - Do not invent or assume information.
        - If the context does not contain enough information,
          clearly state that you cannot answer.
        - Provide a clear and concise answer.
        """
    ),
    (
        "human",
        """
        Question: {question}

        Context: {context}
        """
    )
])


rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a question rewriter.

        Analyze the user's question and reformulate it
        to improve document retrieval.

        Preserve the original intent of the question.
        Make it more specific and search-friendly.

        Return only the rewritten question.
                """


     ),
    (
        "human", """Original question: {question}"""
    )
])


grade_answer_prompt = ChatPromptTemplate.from_messages([
    ("system",
        """You are a strict grading assistant evaluating whether an LLM-generated answer is grounded in and supported by a set of retrieved context documents.

Evaluation Criteria:
- Every factual claim in the answer must be directly supported by the provided context.
- Do not use outside knowledge to validate the answer.
- If the answer contains information not present in the context (hallucinations) or contradicts the context, mark it as not supported.

"""),
    (
        "human", """Context documents:
{context}

Original question:
{question}

Generated answer:
{answer}"""
    )
])

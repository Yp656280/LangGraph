from langchain_core.prompts import ChatPromptTemplate
generate_answer_prompt = ChatPromptTemplate.from_messages([
    (
        "system", """
You have to generate the final answer.

Analyse the context provided and the question asked.

Then generate the final answer.

"""
    ), ("human", """
Here is my question : {question} and here is the context : {context}
""")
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

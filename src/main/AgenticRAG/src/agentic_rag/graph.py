from langgraph.graph import StateGraph, START, END
from state import State
from nodes import grade_node, retrieve_node, rewrite_question, grade_answer, generate_answer, no_answer
graph = StateGraph(State)

MAX_REWRITES = 2
MAX_GENERATIONS = 2


def decide_to_generate(state: State):
    if state['documents']:
        return "generate_answer"

    if state['rewrite_count'] < MAX_REWRITES:
        return "rewrite_question"

    return 'no_answer'


def grader(state: State):
    if state['supported']:
        return "end"

    if state['generation_count'] >= MAX_GENERATIONS:
        return "no_answer"

    return "retry"


graph.add_node("retrieve_node", retrieve_node)

graph.add_node("grade_node", grade_node)

graph.add_node("rewrite_question", rewrite_question)
graph.add_node("no_answer", no_answer)
graph.add_node("generate_answer", generate_answer)
graph.add_node("grade_answer", grade_answer)

graph.add_edge(START, "retrieve_node")

graph.add_edge("retrieve_node", "grade_node")

graph.add_conditional_edges('grade_node', decide_to_generate, {
    "rewrite_question": "rewrite_question",
    "generate_answer": "generate_answer",
    "no_answer": "no_answer"

})

graph.add_edge("rewrite_question", "retrieve_node")
graph.add_edge("generate_answer", "grade_answer")
graph.add_edge("no_answer", END)

graph.add_conditional_edges("grade_answer", grader, {
    "end": END,
    "no_answer": 'no_answer',
    "retry": "generate_answer"

})


if __name__ == "__main__":
    result = app.invoke({
        "question": "What is a node ",
        "documents": [],
        "rewrite_count": 0,
        "answer": "",
        "supported": False,
        "generation_count": 0
    },
        config={"recursion_limit": 20}
    )
    print("Final Answer:", result["answer"])
    print("\nRelevant documents:")
    app = graph.compile()

    png_data = app.get_graph().draw_mermaid_png()

    with open("agentic_rag_graph.png", "wb") as f:
        f.write(png_data)
    for doc in result["documents"]:
        print(doc.page_content)
        print("-------------------")

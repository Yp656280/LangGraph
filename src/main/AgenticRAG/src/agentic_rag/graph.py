from langgraph.graph import StateGraph, START, END
from state import State
from nodes import grade_node, retrieve_node, rewrite_question, generate_answer, no_answer
graph = StateGraph(State)

MAX_REWRITES = 2


def decide_to_generate(state: State):
    if state['documents']:
        return "generate_answer"

    if state['rewrite_count'] < MAX_REWRITES:
        return "rewrite_question"

    return 'no_answer'


graph.add_node("retrieve_node", retrieve_node)

graph.add_node("grade_node", grade_node)

graph.add_node("rewrite_question", rewrite_question)
graph.add_node("no_answer", no_answer)
graph.add_node("generate_answer", generate_answer)

graph.add_edge(START, "retrieve_node")

graph.add_edge("retrieve_node", "grade_node")

graph.add_conditional_edges('grade_node', decide_to_generate, {
    "rewrite_question": "rewrite_question",
    "generate_answer": "generate_answer",
    "no_answer": "no_answer"

})

graph.add_edge("rewrite_question", "retrieve_node")
graph.add_edge("generate_answer", END)
graph.add_edge("no_answer", END)

app = graph.compile()


if __name__ == "__main__":
    result = app.invoke({
        "question": "What is a node ",
        "documents": [],
        "rewrite_count": 0,
        "answer": ""
    },
        config={"recursion_limit": 20}
    )
    print("Final Answer:", result["answer"])
    print("\nRelevant documents:")

    for doc in result["documents"]:
        print(doc.page_content)
        print("-------------------")

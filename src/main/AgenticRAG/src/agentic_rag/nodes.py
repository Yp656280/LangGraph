from grading import grade_chain
from state import State
from ingestion import load_vector_store
from retrieval import create_retriever
from chains import rewrite_chain, generate_answer_chain, grade_answer_chain

vector_store = load_vector_store()
retriever = create_retriever(vector_store)


def grade_node(state: State):
    question = state['question']
    retrieved_documents = state['documents']
    relevant_documents = []
    for document in retrieved_documents:
        ans = grade_chain.invoke({"document": document.page_content,
                                  "question": question})
        if (ans.binary_score == 'yes'):
            relevant_documents.append(document)
    return {"documents": relevant_documents}


def rewrite_question(state: State):
    print('rewriting')
    response = rewrite_chain.invoke({
        'question': state['question']
    })
    return {"question": response.content, 'rewrite_count': state['rewrite_count'] + 1}


def no_answer(state: State):
    if state["documents"]:
        message = (
            "I found relevant documents, but couldn't generate "
            "a sufficiently supported answer."
        )
    else:
        message = (
            "I couldn't find relevant information in the knowledge base."
        )

    return {"answer": message}


def generate_answer(state: State):
    print('final answer')
    context = "\n\n".join(
        document.page_content for document in state['documents'])

    response = generate_answer_chain.invoke({
        'question': state['question'],
        'context': context
    })

    return {'answer': response.answer}


def retrieve_node(state: State):

    return {"documents": retriever.invoke(state['question'])}


def grade_answer(state: State):
    context = "\n\n".join(
        document.page_content for document in state['documents'])
    response = grade_answer_chain.invoke({
        "context": context,
        "question": state['question'],
        "answer": state['answer']
    })
    return {
        'supported': response.supported == 'yes',
        'generation_count': state['generation_count'] + 1
    }

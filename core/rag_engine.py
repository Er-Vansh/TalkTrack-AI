import os
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from core.vector_store import build_vector_store, load_vector_store, get_retriever

try:
    from langchain_core.runnables import RunnablePassthrough as RunnablePassThrough, RunnableLambda
except ImportError:
    from langchain_core.runnables import RunnablePassThrough, RunnableLambda


def get_llm():
    """
    Initializes and returns a ChatMistralAI instance with the specified model and API key.
    """
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY environment variable is not set.")
    
    return ChatMistralAI(model="mistral-small-latest", api_key=api_key, temperature=0.3)


def format_docs(docs):
    """
    Formats the documents retrieved from the vector store for input into the LLM.
    """
    return "\n\n".join([f"Chunk {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])


def build_rag_chain(transcript: str):
    """
    Builds a RAG (Retrieval-Augmented Generation) chain that processes input text using the provided transcript."""

    vector_store = build_vector_store(transcript)
    retriever = get_retriever(vector_store, k=4)

    llm = get_llm()
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert meeting assistant. Answer the user's question based on the provided context from the meeting transcript. If the answer is not present in the context, respond with 'I could not find the answer in the meeting transcript.'. Always be concise and precise. If quoting someone, mention it clearly. Context from the meeting transcript: {context}"),
            ("human", "{question}")
        ]
    )

    rag_chain = (
        RunnablePassThrough()
        | RunnableLambda(lambda q: {"question": q, "context": format_docs(retriever.invoke(q))})
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return rag_chain


def load_rag_chain():
    """
    Loads the RAG chain from the existing vector store.
    """
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, k=4)

    llm = get_llm()
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert meeting assistant. Answer the user's question based on the provided context from the meeting transcript. If the answer is not present in the context, respond with 'I could not find the answer in the meeting transcript.'. Always be concise and precise. If quoting someone, mention it clearly. Context from the meeting transcript: {context}"),
            ("human", "{question}")
        ]
    )

    rag_chain = (
        RunnablePassThrough()
        | RunnableLambda(lambda q: {"question": q, "context": format_docs(retriever.invoke(q))})
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return rag_chain


def ask_question(rag_chain, question: str) -> str:
    """
    Asks a question using the provided RAG chain and returns the answer.
    """
    print(f"Asking question: {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}")
    return answer
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

try:
    from langchain_core.runnables import RunnablePassthrough as RunnablePassThrough, RunnableLambda
except ImportError:
    from langchain_core.runnables import RunnablePassThrough, RunnableLambda

from dotenv import load_dotenv
import os

load_dotenv()

def get_llm():
    """
    Initializes and returns a ChatMistralAI instance with the specified model and API key.
    """
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY environment variable is not set.")
    
    return ChatMistralAI(model="mistral-small-latest", api_key=api_key, temperature=0.3)


def fallback_extract(transcript: str) -> str:
    """Fallback extractor used when the Mistral API key is unavailable."""
    return "No extraction performed. MISTRAL_API_KEY is not configured."


def build_chain(system_prompt: str):
    """
    Builds a chain that processes input text using the provided prompt template and the Mistral AI model.
    """
    try:
        llm = get_llm()
    except ValueError:
        return None
    return (
        RunnablePassThrough() | RunnableLambda(lambda x: {"text": x}) | ChatPromptTemplate.from_messages([("system", system_prompt),("human", "{text}")]) | llm | StrOutputParser()
    )


def extract_action_items(transcript: str) -> str:
    """
    Extracts action items from the given transcript using the Mistral AI model.
    """
    system_prompt = "You are an expert meeting assistant. Extract all action items from the following transcript. Present them in a clear, concise list format. For each provide:\n - Task Description\n -Owner(who is responsible)\n - Due Date(if mentioned)\n - Any relevant context or notes. \n\nEnsure clarity and conciseness, and avoid redundancy."
    chain = build_chain(system_prompt)
    if chain is None:
        return fallback_extract(transcript)
    return chain.invoke(transcript)    
    

def extract_decisions(transcript: str) -> str:
    """
    Extracts decisions made during the meeting from the given transcript using the Mistral AI model.
    """
    system_prompt = "You are an expert meeting assistant. Extract all decisions made during the meeting from the following transcript. Present them in a clear, concise list format. For each decision, provide:\n - Decision Description\n - Any relevant context or notes.\n\nEnsure clarity and conciseness, and avoid redundancy."
    chain = build_chain(system_prompt)
    if chain is None:
        return fallback_extract(transcript)
    return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:
    """
    Extracts questions raised during the meeting from the given transcript using the Mistral AI model.
    """
    system_prompt = "You are an expert meeting assistant. Extract all questions raised during the meeting from the following transcript. Present them in a clear, concise list format. For each question, provide:\n - Question Description\n - Any relevant context or notes.\n\nEnsure clarity and conciseness, and avoid redundancy."
    chain = build_chain(system_prompt)
    if chain is None:
        return fallback_extract(transcript)
    return chain.invoke(transcript)        
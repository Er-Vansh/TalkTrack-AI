from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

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


def summarize_text_fallback(transcript: str) -> str:
    """Fallback summarizer used when the Mistral API key is unavailable."""
    sentences = [s.strip() for s in transcript.split('.') if s.strip()]
    if not sentences:
        return "No transcript available."
    return "\n".join(sentences[:5])
    

def split_transcript(transcript:str) -> list:
    """
    Splits the transcript into smaller chunks for processing.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
        length_function=len
    )
    return text_splitter.split_text(transcript)


def summarize(transcript:str) -> str:
    """
    Summarizes the given transcript using the Mistral AI model.
    """
    try:
        llm = get_llm()
    except ValueError:
        return summarize_text_fallback(transcript)
    
    map_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Summarize the following transcript in a concise manner:"),
            ("human", "{text}")
        ]
    )

    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)
    chunk_summaries = [map_chain.invoke({"text": chunk}) for chunk in chunks]
    combined = "\n".join(chunk_summaries)

    combined_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert meeting summarizer. Combine the following summaries into a single, coherent summary in bullet points. Ensure clarity and conciseness, and avoid redundancy."),
            ("human", "{text}")
        ]
    )

    combined_chain = (
        RunnablePassThrough() | RunnableLambda(lambda x:{"text": x}) | combined_prompt | llm | StrOutputParser()
    )
    return combined_chain.invoke(combined)


def generate_title(transcript: str) -> str:
    """
    Generates a title for the given transcript using the Mistral AI model.
    """
    llm = get_llm()

    title_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert at generating concise and relevant titles for meeting transcripts. generate a short, professional meeting title(max. 8 words). Only return the title, nothing else"),
            ("human", "{text}")
        ]
    )

    title_chain = (
        RunnablePassThrough() | RunnableLambda(lambda x:{"text": x}) | title_prompt | llm | StrOutputParser()
    )
    return title_chain.invoke(transcript[:2000])  # Limit to the first 2000 characters for title generation
import os

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain_text_splitter import RecursiveCharacterTextSplitter

from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcripts"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def get_embeddings():
    """
    Initializes and returns a HuggingFaceEmbeddings instance with the specified model.
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
        )


def build_vector_store(transcript: str) -> Chroma:
    """
    Builds a Chroma vector store from the provided transcript.
    """

    print("Building vector store...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len
    )
    documents = [Document(page_content=chunk, metadata = {'chunk_index': i}) for i, chunk in enumerate(text_splitter.split_text(transcript))]
    embeddings = get_embeddings()
    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME
    )   



def load_vector_store() -> Chroma:
    """
    Loads the Chroma vector store from the specified directory.
    """
    if not os.path.exists(CHROMA_DIR):
        raise FileNotFoundError(f"Chroma directory '{CHROMA_DIR}' does not exist. Please build the vector store first.")
    
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )


def get_retriever(vector_store: Chroma, k: int = 4):
    """
    Returns a retriever from the Chroma vector store.
    """
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )             
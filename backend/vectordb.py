# backend/vectordb.py
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from typing import List




def build_chroma_from_documents(docs: List[Document], embeddings, persist_directory: str = "chroma_db"):
    """Create a Chroma vectorstore from LangChain Document objects and persist it.
    
    Returns the Chroma object.
    """
    vectordb = Chroma.from_documents(docs, embeddings, persist_directory=persist_directory)
    return vectordb




def load_chroma(persist_directory: str, embeddings):
    """Load an existing Chroma DB (created with persist_directory).
    
    If it doesn't exist, you'll get an empty collection and should build it.
    """
    vectordb = Chroma(persist_directory=persist_directory, embedding_function=embeddings)
    return vectordb
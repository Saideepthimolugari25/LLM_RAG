# backend/ingest.py
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter




def load_and_split(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Load PDF and split into smaller Document chunks.
    
    Returns a list of LangChain Document objects with metadata preserved.
    """
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()  # returns list[Document], one per page
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    
    docs = splitter.split_documents(pages)
    return docs
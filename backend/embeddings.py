# backend/embeddings.py
from langchain_community.embeddings import HuggingFaceEmbeddings




def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Return a LangChain-compatible HuggingFaceEmbeddings object.
    
    The model downloads automatically from HF Hub the first time you run.
    """
    return HuggingFaceEmbeddings(model_name=model_name)
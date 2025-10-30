import os
import streamlit as st
from backend.embeddings import get_embedding_model
from backend.rag_chain import get_local_hf_llm, build_qa_chain
from backend.vectordb import build_chroma_from_documents, load_chroma
from backend.ingest import load_and_split

# Constants
PERSIST_DIR = "./chroma_db"
TEMP_PDF = "./temp_uploaded.pdf"

# cache heavy objects
@st.cache_resource
def init_embeddings():
    return get_embedding_model()


@st.cache_resource
def init_llm():
    # device=-1 -> CPU. Change to 0 for GPU if available.
    return get_local_hf_llm(device=-1)


@st.cache_resource
def init_or_load_chroma(_docs, _embeddings):
    # If chroma db exists and is non-empty, load it; otherwise create new
    if os.path.isdir(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        return load_chroma(PERSIST_DIR, _embeddings)
    else:
        return build_chroma_from_documents(_docs, _embeddings, persist_directory=PERSIST_DIR)




st.title("Chat with your PDFs — (HuggingFace LLM + Chroma)")


# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])


if uploaded_file is not None:
    with open(TEMP_PDF, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    with st.spinner("Extracting and chunking PDF — this may take a few seconds..."):
        docs = load_and_split(TEMP_PDF)
    
    st.success(f"Loaded {len(docs)} chunks from the PDF")
    
    embeddings = init_embeddings()
    
    with st.spinner("Building / loading Chroma index (persisting to disk)..."):
        vectordb = init_or_load_chroma(docs, embeddings)
    
    st.success("Index ready — ask something about the PDF below")
    
    # Create chain
    llm = init_llm()
    qa = build_qa_chain(vectordb, llm)
    
    # Chat input area
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    query = st.text_input("Ask a question about the uploaded PDF:")
    
    if query:
        with st.spinner("Thinking..."):
            result = qa({"question": query})
        
        answer = result.get("answer")
        sources = result.get("source_documents", [])
        
        st.markdown("### Answer")
        st.write(answer)
        
        st.markdown("### Retrieved source snippets")
        for i, doc in enumerate(sources):
            st.write(f"**Source {i+1} — metadata:** {doc.metadata}")
            snippet = doc.page_content
            st.write(snippet[:1000] + ("..." if len(snippet) > 1000 else ""))
        
        # append to session history
        st.session_state.chat_history.append({"question": query, "answer": answer})

else:
    st.info("Upload a PDF to get started — try a short research paper or a few-page contract for faster indexing.")
# backend/rag_chain.py
from typing import Optional
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline




def get_local_hf_llm(model_name: str = "google/flan-t5-small", device: int = -1, max_length: int = 512):
    """Create a HuggingFace pipeline and wrap it as a LangChain LLM.
    
    device = -1 -> CPU. If you have GPU, pass device=0 (or device_map via torch).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    text2text_pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=max_length,
    )
    
    llm = HuggingFacePipeline(pipeline=text2text_pipe)
    return llm




def build_qa_chain(vectordb, llm: Optional[HuggingFacePipeline] = None, k: int = 4):
    """Create a conversational retrieval chain that uses vectordb for retrieval.
    
    Returns a LangChain chain object.
    """
    if llm is None:
        llm = get_local_hf_llm()
    
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True,
        output_key="answer"
    )
    
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
    )
    return qa_chain
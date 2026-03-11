import os
import streamlit as st
from dotenv import load_dotenv

# 1. LOAD LOCAL ENVIRONMENT VARIABLES
load_dotenv() 
HF_TOKEN = os.getenv("HF_TOKEN")

# Imports
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace, HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# --- STREAMLIT UI ---
st.set_page_config(page_title="Local RAG Comparison", layout="wide")
st.title("📂 Local RAG: Original vs. Rewritten Query")

# 2. INITIALIZE MODELS (Cached for speed)
@st.cache_resource
def init_llm():
    llm_base = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        task="text-generation",
        max_new_tokens=512,
        temperature=0.1,
        huggingfacehub_api_token=HF_TOKEN
    )
    return ChatHuggingFace(llm=llm_base)

# 3. CORE PROCESSING LOGIC
def run_comparison(user_query, pdf_path):
    # Setup LLM and Embeddings
    llm = init_llm()
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    # Load and Split PDF
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    
    # Create Vector Store (Local FAISS)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Chain 1: The Rewriter
    rewrite_prompt = ChatPromptTemplate.from_template(
        "Rewrite the following query to be specific and optimized for a search engine: {input}"
    )
    rewriter = rewrite_prompt | llm | StrOutputParser()
    rewritten_query = rewriter.invoke({"input": user_query})

    # Chain 2: The RAG Answerer
    qa_prompt = ChatPromptTemplate.from_template("Answer using context:\n{context}\n\nQuestion: {question}")
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | qa_prompt | llm | StrOutputParser()
    )

    # Generate both answers
    ans_original = rag_chain.invoke(user_query)
    ans_rewritten = rag_chain.invoke(rewritten_query)

    return rewritten_query, ans_original, ans_rewritten

# --- UI INTERFACE ---
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")
query = st.text_input("What would you like to ask?")

if uploaded_file and query:
    # Save the file locally so PyPDFLoader can read it
    temp_path = os.path.join("data", uploaded_file.name)
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("Analyzing PDF..."):
        rewritten_q, res_orig, res_new = run_comparison(query, temp_path)

        st.subheader(f"✨ Rewritten: {rewritten_q}")
        
        col1, col2 = st.columns(2)
        with col1:
            st.info("🔵 **Original Query Result**")
            st.write(res_orig)
        with col2:
            st.success("🟢 **Rewritten Query Result**")
            st.write(res_new)

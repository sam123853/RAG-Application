import streamlit as st
import torch
from transformers import pipeline
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
 
# -------------------- Streamlit UI --------------------
st.set_page_config(page_title="RAG App with Prompt", layout="wide")
st.title(" RAG Application using LangChain 1.0.5")
 
uploaded_file = st.file_uploader("Upload a PDF or Text file", type=["pdf", "txt"])
user_question = st.text_input(" Ask a question about your document:")
 
# -------------------- Document Processing --------------------
if uploaded_file is not None:
    try:
        # Save uploaded file locally
        file_path = f"./{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())
 
        # Load document
        if uploaded_file.name.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path)
 
        documents = loader.load()
 
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = text_splitter.split_documents(documents)
        st.success("✅ Document processed successfully!")
 
        # Create embeddings and FAISS vectorstore
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(docs, embeddings)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        st.success("✅ Embeddings and retriever ready!")
 
        # -------------------- Hugging Face Model --------------------
        pipe = pipeline(
            "text2text-generation",
            model="google/flan-t5-large",
            device=0 if torch.cuda.is_available() else -1,
            dtype=torch.float32  
        )
        llm = HuggingFacePipeline(pipeline=pipe)
        st.success("✅ Model loaded successfully!")
 
        # -------------------- Prompt Template --------------------
        prompt_template = """
        You are an AI assistant helping to answer questions based on a given document.
        Use the context provided below to answer the question as accurately as possible.
 
        Context:
        {context}
 
        Question:
        {question}
 
        Answer:
        """
        prompt = PromptTemplate.from_template(prompt_template)
 
        # -------------------- RAG Chain --------------------
        def combine_docs(docs):
            """Combine retrieved document chunks into one string."""
            return "\n\n".join([doc.page_content for doc in docs])
 
        rag_chain = (
            {"context": retriever | combine_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
        )
 
        # -------------------- Get Answer --------------------
        if st.button("🔍 Get Answer"):
            if user_question.strip():
                with st.spinner("Generating answer..."):
                    response = rag_chain.invoke(user_question)
                    st.markdown("### Answer:")
                    st.success(response)
            else:
                st.warning("⚠️ Please enter a question first!")
 
    except Exception as e:
        st.error(f"❌ Error while processing document: {e}")
 
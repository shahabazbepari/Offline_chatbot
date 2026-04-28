import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

DATA_DIR = "data"
DB_DIR = "database"
MODEL_NAME = "llama3.2:1b"

def process_documents():
    """Load PDFs from data folder, split into chunks, and index in FAISS."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(DB_DIR, exist_ok=True)

    files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith('.pdf')]
    if not files:
        return False, "No PDFs found in the data folder."

    loader = PyPDFDirectoryLoader(DATA_DIR)
    docs = loader.load()

    if not docs:
        return False, "Failed to load text from the PDFs."

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model=MODEL_NAME)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(DB_DIR)

    return True, f"Indexed {len(chunks)} chunks from {len(files)} files."

def query_documents(query):
    """Retrieve relevant chunks and generate an answer using Ollama."""
    index_file = os.path.join(DB_DIR, "index.faiss")
    if not os.path.exists(index_file):
        return "Database not found. Please upload and process documents first."

    embeddings = OllamaEmbeddings(model=MODEL_NAME)
    vectorstore = FAISS.load_local(DB_DIR, embeddings, allow_dangerous_deserialization=True)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    llm = Ollama(model=MODEL_NAME)

    prompt_template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

{context}

Question: {question}
Answer:"""
    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
        chain_type_kwargs={"prompt": PROMPT}
    )

    result = qa_chain.invoke({"query": query})
    return result.get("result", "No result returned.")

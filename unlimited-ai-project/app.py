import streamlit as st
import os
from logic import process_documents, query_documents

DATA_DIR = "data"

st.set_page_config(page_title="Unlimited Offline AI", page_icon="🤖")

st.title("Unlimited Offline AI Chatbot")
st.markdown("Powered by **Ollama (Llama 3.2 1B)** and **FAISS**.")

st.sidebar.header("Document Upload")
uploaded_files = st.sidebar.file_uploader("Upload your PDFs", type=["pdf"], accept_multiple_files=True)

if st.sidebar.button("Process Documents"):
    if uploaded_files:
        os.makedirs(DATA_DIR, exist_ok=True)
        for f in uploaded_files:
            file_path = os.path.join(DATA_DIR, f.name)
            with open(file_path, "wb") as out_file:
                out_file.write(f.getbuffer())

        with st.spinner("Processing documents (this might take a while on an i3)..."):
            success, msg = process_documents()
            if success:
                st.sidebar.success(msg)
            else:
                st.sidebar.error(msg)
    else:
        st.sidebar.warning("Please upload at least one PDF file first.")

st.header("Chat")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = query_documents(prompt)
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})

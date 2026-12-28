import streamlit as st
from dotenv import load_dotenv
import tempfile
import os
import time

load_dotenv()

from rag.loader import load_pdf
from rag.embedding import get_vector_store
from rag.chain import execute_chain
from rag.retriever import HybridRetriever
from rag.reranker import rerank

st.set_page_config(page_title="DocuMind", page_icon="🧠", layout="wide")

st.title("🧠 DocuMind")
st.caption("Chat with any PDF using AI")

# ---- SIDEBAR ----
with st.sidebar:
    st.header("📄 Upload your PDF")
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf",
        key=f"uploader_{st.session_state.uploader_key}"
    )

    # initialize processed files tracker
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()

    if uploaded_file:
        if uploaded_file.name not in st.session_state.processed_files:
            with st.spinner(f"Processing {uploaded_file.name}..."):

                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                chunks = load_pdf(tmp_path, uploaded_file.name)
                os.unlink(tmp_path)

                if "vector_store" not in st.session_state:
                    st.session_state.vector_store = get_vector_store(chunks)
                    st.session_state.chunks = chunks
                else:
                    st.session_state.vector_store.add_documents(chunks)
                    st.session_state.chunks += chunks

                st.session_state.processed_files.add(uploaded_file.name)

            st.success(f"✅ {uploaded_file.name} loaded — {len(chunks)} chunks.")
        else:
            st.info(f"{uploaded_file.name} already processed.")

    # show loaded PDFs
    if st.session_state.processed_files:
        st.markdown("**Loaded PDFs:**")
        for name in st.session_state.processed_files:
            st.caption(f"📄 {name}")

    # reset button
    if st.button("🗑️ Clear and upload new PDF"):
        if "vector_store" in st.session_state:
            st.session_state.vector_store.delete_collection()
        st.session_state.uploader_key += 1
        for key in ["vector_store", "messages", "processed_files", "chunks"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

# ---- CHAT AREA ----

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask something about your PDF..."):

    if "vector_store" not in st.session_state:
        st.warning("Please upload a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                retriever = HybridRetriever(
                    st.session_state.vector_store,
                    st.session_state.chunks,
                    k=20,
                )
                sources = retriever.invoke(question)
                sources = rerank(question, sources, 4)
                answer = execute_chain(sources, question)

            st.markdown(answer)

            with st.expander("📚 Sources"):
                for i, doc in enumerate(sources):
                    page = doc.metadata["page"] + 1
                    source = doc.metadata["source"]
                    st.markdown(f"**{i+1}. {source} — Page {page}**")
                    st.caption(doc.page_content[:300] + "...")

        st.session_state.messages.append({"role": "assistant", "content": answer})
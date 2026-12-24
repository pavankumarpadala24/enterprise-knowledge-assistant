import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Enterprise Knowledge Assistant")
st.title("Enterprise Knowledge Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Knowledge base")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, MD or CSV", type=["pdf", "txt", "md", "csv"], accept_multiple_files=True
    )
    if st.button("Index documents") and uploaded_files:
        payload = [("files", (item.name, item.getvalue())) for item in uploaded_files]
        reply = requests.post(f"{API_URL}/upload", files=payload, timeout=600)
        if reply.ok:
            st.success(f"Indexed {reply.json()['chunk_count']} chunks")
        else:
            st.error(reply.json().get("detail", "Indexing failed"))
    if st.button("Clear chat"):
        st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about your documents")
if question:
    history = [{"role": item["role"], "content": item["content"]} for item in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    reply = requests.post(
        f"{API_URL}/ask", json={"question": question, "history": history}, timeout=300
    )
    with st.chat_message("assistant"):
        if not reply.ok:
            st.error(reply.json().get("detail", "Request failed"))
        else:
            result = reply.json()
            st.markdown(result["answer"])
            if result["outcome"] == "answered" and not result["grounded"]:
                st.warning("Some claims in this answer could not be verified against the sources.")
            if result["citations"]:
                with st.expander("Sources"):
                    for citation in result["citations"]:
                        st.markdown(f"**[{citation['index']}] {citation['source']}, page {citation['page']}**")
                        st.caption(citation["preview"])
            with st.expander("Pipeline trace"):
                st.table(result["trace"])
            st.session_state.messages.append({"role": "assistant", "content": result["answer"]})

import streamlit as st
import uuid
from rag.vectorstore import load_vectorstore, get_retriever
from rag.chain import build_rag_chain, ask

st.set_page_config(page_title="RAG Chat", page_icon="📚", layout="wide")
st.title(" RAG Document Chat")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chain" not in st.session_state:
    try:
        vectorstore = load_vectorstore()
        retriever = get_retriever(vectorstore, k=4)
        st.session_state.chain = build_rag_chain(retriever)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 View source chunks"):
                for i, doc in enumerate(msg["sources"], 1):
                    st.markdown(f"**Chunk {i}** — Page `{doc.metadata.get('page', '?')}`")
                    st.caption(doc.page_content[:300] + "...")

if prompt := st.chat_input("Ask something about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = ask(
                st.session_state.chain,
                prompt,
                st.session_state.session_id
            )
        st.write(answer)
        if sources:
            with st.expander("📎 View source chunks"):
                for i, doc in enumerate(sources, 1):
                    st.markdown(f"**Chunk {i}** — Page `{doc.metadata.get('page', '?')}`")
                    st.caption(doc.page_content[:300] + "...")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })

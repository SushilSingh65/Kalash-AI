# ============================================================
# ui/app.py — Kalash AI Web Interface (Streamlit)
#
# Run with: streamlit run ui/app.py
# Opens a chat UI in your browser at http://localhost:8501
# ============================================================

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
from config import CONFIG
from memory import Memory
from llm_client import get_response
from rag_engine import RAGEngine
from tools.tool_manager import ToolManager

# ── Page setup ───────────────────────────────────────────────
st.set_page_config(
    page_title="Kalash AI",
    page_icon="🤖",
    layout="centered"
)

st.title("Kalash AI")
st.caption(f"Local model: `{CONFIG['model_name']}` · Running on your machine · Zero cost")

# ── Initialize components (cached so they don't reload every message) ──
@st.cache_resource
def init_components():
    memory  = Memory()
    rag     = RAGEngine()
    tools   = ToolManager()
    rag.load_documents()
    return memory, rag, tools

memory, rag, tools = init_components()

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("Kalash AI Controls")

    st.metric("Model", CONFIG["model_name"])
    st.metric("Doc chunks indexed", rag.count())
    st.metric("Messages in memory", len(memory.get_history()))

    if st.button("Clear Memory"):
        memory.clear()
        st.success("Memory cleared!")
        st.rerun()

    if st.button("Reload Documents"):
        rag.load_documents()
        st.success("Documents reloaded!")
        st.rerun()

    st.divider()
    st.subheader("Upload a document")
    uploaded = st.file_uploader("Add to knowledge base",
                                type=["txt", "pdf", "md"])
    if uploaded:
        save_path = os.path.join(CONFIG["docs_folder"], uploaded.name)
        os.makedirs(CONFIG["docs_folder"], exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(uploaded.getbuffer())
        rag.load_documents()
        st.success(f"Uploaded and indexed: {uploaded.name}")

    st.divider()
    st.caption("Built with Ollama + ChromaDB\nPhase 3 of Kalash AI")

# ── Chat display ──────────────────────────────────────────────
for msg in memory.get_history():
    role = "user" if msg["role"] == "user" else "assistant"
    with st.chat_message(role):
        st.markdown(msg["content"])

# ── Chat input ────────────────────────────────────────────────
if prompt := st.chat_input("Ask Kalash AI anything..."):

    # Show user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run tools if needed
    tool_name, tool_result = tools.detect_and_run(prompt)
    if tool_name and tool_result:
        st.info(f"🔧 **Tool used: {tool_name}**\n\n{tool_result}")

    # Add to memory
    memory.add("user", prompt)

    # Get and show AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = get_response(
                memory,
                rag_engine=rag,
                tool_result=tool_result,
                system_prompt=CONFIG["system_prompt"]
            )
        st.markdown(response)

    memory.add("assistant", response)

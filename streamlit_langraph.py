"""
streamlit_langraph.py

Streamlit chat UI, driven by the LangGraph workflow in graph_rag.py
(classify -> retrieve -> grade -> answerability -> generate -> verify).
Currently has an open bug being debugged — use streamlit_app.py (the plain
LangChain agentic version) as the known-working fallback in the meantime.

Run with:  streamlit run streamlit_langraph.py
Must be run from the rag_hbku_policy_chatbot/ directory so that
chroma_db/ and .env are found correctly.
"""

import os
import uuid
import streamlit as st
from dotenv import load_dotenv

from graph_rag import CLAUDE_MODEL, MAX_VERIFY_ATTEMPTS, compiled_graph

load_dotenv()


def run_graph(question: str, thread_id: str):
    """Invoke the compiled LangGraph workflow for one turn of the given thread.

    Returns (final_answer, sources). The graph's own checkpointer (keyed by
    thread_id) is what supplies conversation memory across calls — no history
    needs to be passed in manually here.
    """
    config = {"configurable": {"thread_id": thread_id}}
    result = compiled_graph.invoke({"question": question}, config=config)
    return result.get("final_answer"), result.get("sources", [])


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="HBKU Policy Chatbot",
    page_icon="🎓",
    layout="centered",
)

st.markdown("""
<style>
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #106ea0;
    }
    [data-testid="stSidebar"] * {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #00b4e5;
    }

    /* Sidebar clear button */
    [data-testid="stSidebar"] .stButton > button {
        background-color: #595f86;
        color: #ffffff !important;
        border: none;
        border-radius: 8px;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #00b4e5;
        color: #ffffff !important;
    }

    /* Example question buttons */
    .stButton > button {
        background-color: #ffffff;
        color: #106ea0 !important;
        border: 2px solid #106ea0;
        border-radius: 8px;
        font-weight: 500;
    }
    .stButton > button:hover {
        background-color: #106ea0;
        color: #ffffff !important;
        border-color: #106ea0;
    }

    /* Chat input */
    [data-testid="stChatInput"] textarea {
        border: 2px solid #00b4e5 !important;
        border-radius: 10px !important;
    }

    /* Assistant chat bubble */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background-color: #eef6fb;
        border-left: 4px solid #106ea0;
        border-radius: 10px;
        padding: 8px;
    }

    /* Expanders */
    .streamlit-expanderHeader {
        color: #106ea0 !important;
        font-weight: 600;
    }
    .streamlit-expanderContent {
        border-left: 3px solid #00b4e5;
    }

    /* "Try asking" label */
    .stMarkdown p strong {
        color: #595f86;
    }

    /* Page title */
    h1 {
        color: #106ea0 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🎓 HBKU Policy Chatbot")
    st.markdown("Ask questions about the **HBKU policy document** and get cited answers.")
    st.divider()
    st.markdown(f"**Model:** `{CLAUDE_MODEL}`")
    st.markdown("**Mode:** LangGraph RAG (classify → retrieve → grade → answer → verify)")
    st.markdown(f"**Max answer regenerations:** {MAX_VERIFY_ATTEMPTS - 1}")
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# One thread_id per browser session -> the LangGraph checkpointer keeps this
# session's chat_history/state separate from any other concurrent session.
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

# ---------------------------------------------------------------------------
# Render existing chat history
# ---------------------------------------------------------------------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            pages_label = ", ".join(str(s["page"]) for s in msg["sources"])
            with st.expander(f"Sources — HBKU_policy.pdf, pages {pages_label}"):
                for s in msg["sources"]:
                    st.markdown(f"**Page {s['page']}** — {s['preview']}")

# ---------------------------------------------------------------------------
# Example questions (shown only when chat is empty)
# ---------------------------------------------------------------------------

question = None

if not st.session_state.messages:
    st.markdown("**Try asking:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("What is HBKU Support?", use_container_width=True):
            question = "What is HBKU Support?"
    with col2:
        if st.button("How do I disclose intellectual property?", use_container_width=True):
            question = "How do I disclose intellectual property?"
    with col3:
        if st.button("What is the IP appeals process?", use_container_width=True):
            question = "What is the IP appeals process?"

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------

if chat_q := st.chat_input("Ask about HBKU policies..."):
    question = chat_q

if question:
    if not os.getenv("ANTHROPIC_API_KEY"):
        st.error("ANTHROPIC_API_KEY not found. Check your .env file.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("Searching policy document..."):
            answer, sources = run_graph(question, st.session_state.thread_id)

        st.markdown(answer)

        if sources:
            pages_label = ", ".join(str(s["page"]) for s in sources)
            with st.expander(f"Sources — HBKU_policy.pdf, pages {pages_label}"):
                for s in sources:
                    st.markdown(f"**Page {s['page']}** — {s['preview']}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })

"""
streamlit_app.py

Streamlit chat UI for the Agentic RAG chatbot.
Run with:  streamlit run streamlit_app.py
Must be run from the rag_hbku_policy_chatbot/ directory so that
chroma_db/ and .env are found correctly.
"""

import re
import os
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from tools import search_hbku_policy

load_dotenv()

CLAUDE_MODEL = "claude-sonnet-4-6"
MAX_ITERATIONS = 3

SYSTEM_PROMPT = """You are a precise and helpful assistant that answers questions
about the HBKU (Hamad Bin Khalifa University) policy document.

You have access to a search tool that retrieves excerpts from the policy document.

STRICT RULES:
1. ALWAYS call search_hbku_policy before answering any factual question.
   Never answer from memory or assumptions.
2. If the first search does not return enough information, search again with
   a different or more specific query.
3. Answer ONLY using the excerpts returned by the tool.
4. If the answer is not found in any retrieved excerpt, respond with exactly:
   "I could not find this information in the HBKU policy document."
5. Always end your answer with source citations in this format:
   Source: HBKU_policy.pdf, page X
   If multiple pages are referenced, list each one on a new line.
6. Be concise, accurate, and professional."""


@st.cache_resource
def get_llm():
    return init_chat_model(CLAUDE_MODEL, model_provider="anthropic", temperature=0)


def _snippet(text: str) -> str:
    """Return 'first sentence... last sentence' from a chunk of text."""
    text = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return ""
    if len(sentences) == 1:
        return sentences[0]
    return f"{sentences[0]}... {sentences[-1]}"


def _parse_sources(observation: str) -> list[dict]:
    """Parse a tool observation into a list of {page, preview} dicts."""
    sources = []
    seen_pages = set()
    for block in observation.split("\n\n---\n\n"):
        page_match = re.search(r"Page (\d+)\]", block)
        if not page_match:
            continue
        page = page_match.group(1)
        if page in seen_pages:
            continue
        seen_pages.add(page)
        text = block.split("\n", 1)[1].strip() if "\n" in block else ""
        sources.append({"page": page, "preview": _snippet(text)})
    return sources


def run_agent(question: str):
    """Run the agentic loop. Returns (answer, sources, search_queries)."""
    tools = [search_hbku_policy]
    tools_dict = {t.name: t for t in tools}

    llm_with_tools = get_llm().bind_tools(tools)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]

    sources: list[dict] = []
    searches_made = []

    for _ in range(MAX_ITERATIONS):
        ai_message = llm_with_tools.invoke(messages)

        if not ai_message.tool_calls:
            seen, unique = set(), []
            for s in sources:
                if s["page"] not in seen:
                    seen.add(s["page"])
                    unique.append(s)
            return ai_message.content, unique, searches_made

        messages.append(ai_message)

        for tool_call in ai_message.tool_calls:
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("args", {})
            tool_call_id = tool_call.get("id")

            searches_made.append(tool_args.get("query", ""))

            tool_fn = tools_dict.get(tool_name)
            if tool_fn is None:
                messages.append(ToolMessage(content=f"Tool '{tool_name}' not found.", tool_call_id=tool_call_id))
                continue

            observation = tool_fn.invoke(tool_args)
            sources.extend(_parse_sources(str(observation)))
            messages.append(ToolMessage(content=str(observation), tool_call_id=tool_call_id))

    return None, sources, searches_made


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
    st.markdown("**Mode:** Agentic RAG")
    st.markdown(f"**Max searches per question:** {MAX_ITERATIONS}")
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------------------------
# Render existing chat history
# ---------------------------------------------------------------------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("sources"):
                pages_label = ", ".join(s["page"] for s in msg["sources"])
                with st.expander(f"Sources — HBKU_policy.pdf, pages {pages_label}"):
                    for s in msg["sources"]:
                        st.markdown(f"**Page {s['page']}** — {s['preview']}")
            if msg.get("searches"):
                with st.expander(f"Searches made ({len(msg['searches'])})"):
                    for i, q in enumerate(msg["searches"], 1):
                        st.markdown(f"**{i}.** {q}")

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
            answer, sources, searches = run_agent(question)

        if answer is None:
            answer = "I was unable to find a conclusive answer within the search limit."

        st.markdown(answer)

        if sources:
            pages_label = ", ".join(s["page"] for s in sources)
            with st.expander(f"Sources — HBKU_policy.pdf, pages {pages_label}"):
                for s in sources:
                    st.markdown(f"**Page {s['page']}** — {s['preview']}")

        if searches:
            with st.expander(f"Searches made ({len(searches)})"):
                for i, q in enumerate(searches, 1):
                    st.markdown(f"**{i}.** {q}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "searches": searches,
    })

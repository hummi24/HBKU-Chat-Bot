"""
graph_rag.py

LangGraph control layer on top of the existing Chroma retriever + Claude LLM
(tools.py / chatbot.py). LangGraph is used only for workflow control here —
no new vector store, embeddings, or LLM configuration are introduced.

Graph flow:
  START -> classify_question
    -> off_topic                         -> fallback_response -> END
    -> on_topic  -> retrieve_docs -> grade_retrieval
         -> not_relevant                 -> fallback_response -> END
         -> relevant -> check_answerability
              -> not_answerable          -> fallback_response -> END
              -> answerable -> generate_answer -> verify_answer
                   -> supported                    -> finalize_answer -> END
                   -> unsupported (1st time)        -> generate_answer  (retry once)
                   -> unsupported (already retried)  -> fallback_response -> END

Checkpointing:
  InMemorySaver persists graph state per `thread_id`, giving each Streamlit
  chat session its own running `chat_history` across turns. For production
  (persistence across process restarts / multiple workers), swap it for a
  durable checkpointer, e.g.:

      from langgraph.checkpoint.sqlite import SqliteSaver
      checkpointer = SqliteSaver.from_conn_string("checkpoints.db")

  (requires `pip install langgraph-checkpoint-sqlite`)
"""

import os
from typing import Annotated, Optional, TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from prompts import (
    ANSWERABLE_PROMPT,
    ANSWER_SYSTEM_PROMPT,
    CLASSIFY_PROMPT,
    FALLBACK_MESSAGE,
    GRADE_PROMPT,
    VERIFY_PROMPT,
)
from tools import PDF_FILENAME, get_retriever

CLAUDE_MODEL = "claude-sonnet-4-6"
TOP_K = 4
MAX_VERIFY_ATTEMPTS = 2  # 1 initial generation + 1 retry, then fallback

_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = init_chat_model(CLAUDE_MODEL, model_provider="anthropic", temperature=0)
    return _llm


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class GraphState(TypedDict):
    question: str
    chat_history: Annotated[list[BaseMessage], add_messages]
    retrieved_docs: list[Document]
    is_relevant: str
    is_answerable: str
    draft_answer: str
    final_answer: str
    sources: list[dict]
    error: Optional[str]
    # Internal routing fields (not part of the required list, but needed
    # by the conditional edges below):
    topic: str            # "on_topic" / "off_topic"
    verification: str     # "supported" / "unsupported"
    verify_attempts: int  # guards the single-retry loop


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_docs(docs: list[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page", 0) + 1
        source = os.path.basename(doc.metadata.get("source", PDF_FILENAME))
        parts.append(f"[Excerpt {i} — {source}, Page {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def _snippet(text: str, max_len: int = 220) -> str:
    text = " ".join(text.split())
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0] + "..."


def _extract_sources(docs: list[Document]) -> list[dict]:
    sources, seen = [], set()
    for doc in docs:
        page = doc.metadata.get("page", 0) + 1
        source = os.path.basename(doc.metadata.get("source", PDF_FILENAME))
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "source": source,
            "page": page,
            "chunk_id": doc.metadata.get("id") or doc.metadata.get("chunk_id"),
            "preview": _snippet(doc.page_content),
        })
    return sources


def _ask_label(prompt: str) -> str:
    """One-shot strict single-word grading call."""
    response = get_llm().invoke([SystemMessage(content=prompt)])
    return response.content.strip().lower()


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def classify_question(state: GraphState) -> dict:
    label = _ask_label(CLASSIFY_PROMPT.format(question=state["question"]))
    topic = "on_topic" if label.startswith("on_topic") else "off_topic"
    return {"topic": topic, "chat_history": [HumanMessage(content=state["question"])]}


def retrieve_docs(state: GraphState) -> dict:
    retriever = get_retriever(k=TOP_K)
    docs = retriever.invoke(state["question"])
    return {"retrieved_docs": docs}


def grade_retrieval(state: GraphState) -> dict:
    context = _format_docs(state["retrieved_docs"])
    label = _ask_label(GRADE_PROMPT.format(question=state["question"], context=context))
    is_relevant = "relevant" if label.startswith("relevant") else "not_relevant"
    return {"is_relevant": is_relevant}


def check_answerability(state: GraphState) -> dict:
    context = _format_docs(state["retrieved_docs"])
    label = _ask_label(ANSWERABLE_PROMPT.format(question=state["question"], context=context))
    is_answerable = "answerable" if label.startswith("answerable") else "not_answerable"
    return {"is_answerable": is_answerable}


def generate_answer(state: GraphState) -> dict:
    context = _format_docs(state["retrieved_docs"])
    user_message = (
        "Use the following excerpts from the HBKU policy document to answer the question.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {state['question']}\n\n"
        "Answer based only on the context above. If part of the answer is not "
        "covered, say so. End with source citations (filename and page numbers)."
    )
    response = get_llm().invoke([
        SystemMessage(content=ANSWER_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ])
    return {
        "draft_answer": response.content,
        "sources": _extract_sources(state["retrieved_docs"]),
    }


def verify_answer(state: GraphState) -> dict:
    context = _format_docs(state["retrieved_docs"])
    label = _ask_label(VERIFY_PROMPT.format(context=context, answer=state["draft_answer"]))
    verification = "supported" if label.startswith("supported") else "unsupported"
    attempts = state.get("verify_attempts", 0) + 1
    return {"verification": verification, "verify_attempts": attempts}


def finalize_answer(state: GraphState) -> dict:
    return {
        "final_answer": state["draft_answer"],
        "error": None,
        "chat_history": [AIMessage(content=state["draft_answer"])],
    }


def fallback_response(state: GraphState) -> dict:
    return {
        "final_answer": FALLBACK_MESSAGE,
        "sources": [],
        "chat_history": [AIMessage(content=FALLBACK_MESSAGE)],
    }


# ---------------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------------

def route_after_classify(state: GraphState) -> str:
    return "retrieve_docs" if state["topic"] == "on_topic" else "fallback_response"


def route_after_grade(state: GraphState) -> str:
    return "check_answerability" if state["is_relevant"] == "relevant" else "fallback_response"


def route_after_answerability(state: GraphState) -> str:
    return "generate_answer" if state["is_answerable"] == "answerable" else "fallback_response"


def route_after_verify(state: GraphState) -> str:
    if state["verification"] == "supported":
        return "finalize_answer"
    if state.get("verify_attempts", 0) < MAX_VERIFY_ATTEMPTS:
        return "generate_answer"  # single retry
    return "fallback_response"


# ---------------------------------------------------------------------------
# Build + compile
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    graph.add_node("classify_question", classify_question)
    graph.add_node("retrieve_docs", retrieve_docs)
    graph.add_node("grade_retrieval", grade_retrieval)
    graph.add_node("check_answerability", check_answerability)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("verify_answer", verify_answer)
    graph.add_node("finalize_answer", finalize_answer)
    graph.add_node("fallback_response", fallback_response)

    graph.set_entry_point("classify_question")

    graph.add_conditional_edges(
        "classify_question",
        route_after_classify,
        {"retrieve_docs": "retrieve_docs", "fallback_response": "fallback_response"},
    )
    graph.add_edge("retrieve_docs", "grade_retrieval")
    graph.add_conditional_edges(
        "grade_retrieval",
        route_after_grade,
        {"check_answerability": "check_answerability", "fallback_response": "fallback_response"},
    )
    graph.add_conditional_edges(
        "check_answerability",
        route_after_answerability,
        {"generate_answer": "generate_answer", "fallback_response": "fallback_response"},
    )
    graph.add_edge("generate_answer", "verify_answer")
    graph.add_conditional_edges(
        "verify_answer",
        route_after_verify,
        {
            "finalize_answer": "finalize_answer",
            "generate_answer": "generate_answer",
            "fallback_response": "fallback_response",
        },
    )
    graph.add_edge("finalize_answer", END)
    graph.add_edge("fallback_response", END)

    return graph


# InMemorySaver: fine for local dev — state lives only in this process.
# See module docstring for how to swap in a persistent checkpointer.
checkpointer = InMemorySaver()
compiled_graph = build_graph().compile(checkpointer=checkpointer)

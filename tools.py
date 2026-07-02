"""
tools.py

Defines the LangChain tools available to the RAG agent.
The vector store is loaded lazily on first tool call.
"""

import os
from langchain.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_DB_DIR = "chroma_db"
COLLECTION_NAME = "hbku_policy"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PDF_FILENAME = "HBKU_policy.pdf"
TOP_K = 4

_vector_store = None


def _load_vector_store():
    print("  [Loading embedding model and ChromaDB...]")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    store = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )
    count = store._collection.count()
    print(f"  [ChromaDB ready — {count} chunks available]\n")
    return store


def _get_vector_store():
    global _vector_store
    if _vector_store is None:
        _vector_store = _load_vector_store()
    return _vector_store


def get_retriever(k: int = TOP_K):
    """Expose the existing Chroma store as a retriever, for use outside the @tool wrapper."""
    if not os.path.exists(CHROMA_DB_DIR):
        raise FileNotFoundError(
            f"ChromaDB not found at '{CHROMA_DB_DIR}/'. Run create_embeddings.py first."
        )
    store = _get_vector_store()
    return store.as_retriever(search_kwargs={"k": k})


@tool
def search_hbku_policy(query: str) -> str:
    """Search the HBKU policy document for information relevant to the query.
    Returns text excerpts with their page numbers. Always call this tool
    before answering any question about HBKU policies."""
    print(f"    >> Executing search_hbku_policy(query='{query}')")

    if not os.path.exists(CHROMA_DB_DIR):
        return "ERROR: ChromaDB not found. Run create_embeddings.py first."

    store = _get_vector_store()
    results = store.similarity_search(query=query, k=TOP_K)

    if not results:
        return "No relevant excerpts found for this query."

    parts = []
    for i, chunk in enumerate(results, 1):
        page = chunk.metadata.get("page", 0) + 1
        parts.append(
            f"[Excerpt {i} — {PDF_FILENAME}, Page {page}]\n{chunk.page_content}"
        )

    return "\n\n---\n\n".join(parts)

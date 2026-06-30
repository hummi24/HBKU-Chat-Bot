"""
chatbot.py

RUNTIME CHATBOT SCRIPT
Run this after create_embeddings.py has finished successfully.

How it works (each question):
  1. Load the persisted Chroma vector database from disk
  2. Embed the user's question using the same local HuggingFace model
  3. Find the top-K most similar text chunks in Chroma
  4. Send those chunks + the question to Claude as context
  5. Claude answers using ONLY the provided context
  6. Print the answer with source citations (filename + page number)
"""

import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage


# Load ANTHROPIC_API_KEY from .env file
load_dotenv()

# ---------------------------------------------------------------------------
# Configuration — must match what was used in create_embeddings.py
# ---------------------------------------------------------------------------

CHROMA_DB_DIR = "chroma_db"
COLLECTION_NAME = "hbku_policy"
PDF_FILENAME = "HBKU_policy.pdf"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# How many chunks to retrieve per question (more = more context, higher cost)
TOP_K = 4

# Claude model — claude-sonnet-4-6 supports temperature=0 for factual answers
CLAUDE_MODEL = "claude-sonnet-4-6"
TEMPERATURE = 0      # 0 = deterministic, factual answers (no creativity)
MAX_TOKENS = 2048    # Max length of Claude's response

# ---------------------------------------------------------------------------
# System prompt — instructs Claude how to behave
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a precise and helpful assistant that answers questions about the HBKU (Hamad Bin Khalifa University) policy document.

STRICT RULES:
1. Answer ONLY using the context excerpts provided below the question.
2. Do NOT use any outside knowledge, assumptions, or general information.
3. If the answer is not clearly found in the context, respond with exactly:
   "I could not find this information in the HBKU policy document."
4. Always end your answer with source citations in this format:
   Source: HBKU_policy.pdf, page X
   If multiple pages are referenced, list each one on a new line.
5. Be concise, accurate, and professional."""


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def load_vector_store():
    """Load the persisted Chroma database from disk (no re-embedding)."""

    if not os.path.exists(CHROMA_DB_DIR):
        print(f"\n[ERROR] Chroma database not found at '{CHROMA_DB_DIR}/'")
        print("  Please run create_embeddings.py first.")
        return None

    print("Loading embedding model (needed to embed your question)...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print(f"Loading Chroma database from '{CHROMA_DB_DIR}/'...")
    vector_store = Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    count = vector_store._collection.count()
    print(f"Database loaded. Total chunks available: {count}\n")
    return vector_store


def retrieve_chunks(vector_store, question):
    """Perform similarity search and return the top-K relevant chunks."""
    results = vector_store.similarity_search(query=question, k=TOP_K)
    return results


def print_debug_chunks(chunks):
    """Show the raw chunks retrieved from the database (for transparency)."""
    print("\n" + "-" * 60)
    print(f"  DEBUG: Top {len(chunks)} chunks retrieved from Chroma")
    print("-" * 60)
    for i, chunk in enumerate(chunks, 1):
        # PyPDFLoader stores page as 0-based index, so add 1 for display
        page = chunk.metadata.get("page", 0) + 1
        source = os.path.basename(chunk.metadata.get("source", PDF_FILENAME))
        preview = chunk.page_content[:200].replace("\n", " ")
        print(f"\n  Chunk {i}  |  {source}  |  Page {page}")
        print(f"  \"{preview}...\"")
    print("-" * 60 + "\n")


def build_context_string(chunks):
    """Format retrieved chunks into a single context block for Claude."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        page = chunk.metadata.get("page", 0) + 1
        source = os.path.basename(chunk.metadata.get("source", PDF_FILENAME))
        parts.append(
            f"[Excerpt {i} — {source}, Page {page}]\n"
            f"{chunk.page_content}"
        )
    return "\n\n---\n\n".join(parts)


def ask_claude(llm, question, context):
    """Send the question + context to Claude and return its answer."""

    user_message = (
        "Use the following excerpts from the HBKU policy document to answer the question.\n\n"
        "CONTEXT:\n"
        f"{context}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer based only on the context above. "
        "If the answer is not there, say so. "
        "End with source citations (filename and page numbers)."
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message)
    ]

    response = llm.invoke(messages)
    return response.content


# ---------------------------------------------------------------------------
# Main chatbot loop
# ---------------------------------------------------------------------------

def main():
    print("\n" + "=" * 60)
    print("  HBKU Policy RAG Chatbot")
    print("=" * 60)
    print(f"  Model  : {CLAUDE_MODEL}")
    print(f"  Chunks : retrieving top {TOP_K} per question")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 60 + "\n")

    # Step 1: Load the vector store from disk
    vector_store = load_vector_store()
    if vector_store is None:
        return

    # Step 2: Verify the Anthropic API key exists
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("[ERROR] ANTHROPIC_API_KEY not found.")
        print("  Create a .env file in this folder with:")
        print("  ANTHROPIC_API_KEY=your-key-here")
        return

    # Step 3: Initialize the Claude LLM
    print(f"Initializing Claude ({CLAUDE_MODEL})...\n")
    llm = ChatAnthropic(
        model=CLAUDE_MODEL,
        temperature=TEMPERATURE,
        anthropic_api_key=api_key,
        max_tokens=MAX_TOKENS
    )

    print("Ready! Ask your question below.\n")
    print("-" * 60)

    # Step 4: Interactive question loop
    while True:
        try:
            question = input("\nYour question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if question.lower() in {"quit", "exit", "q", "bye"}:
            print("Goodbye!")
            break

        if not question:
            print("  (Please enter a question.)")
            continue

        # Retrieve relevant chunks
        print("\nSearching the HBKU policy document...")
        chunks = retrieve_chunks(vector_store, question)

        # Show debug info so you can see which pages were used
        print_debug_chunks(chunks)

        # Build context and call Claude
        context = build_context_string(chunks)
        print("Asking Claude...\n")
        answer = ask_claude(llm, question, context)

        # Print the final answer
        print("=" * 60)
        print("ANSWER:")
        print("=" * 60)
        print(answer)
        print("=" * 60)


if __name__ == "__main__":
    main()

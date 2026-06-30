"""
create_embeddings.py

ONE-TIME SETUP SCRIPT
Run this script once to:
  1. Load the HBKU policy PDF
  2. Split it into overlapping text chunks
  3. Convert chunks to vector embeddings using a local HuggingFace model
  4. Store the embeddings in a persistent Chroma vector database on disk

After this runs successfully, use chatbot.py to ask questions.
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load environment variables from .env file (not strictly needed here,
# but good practice to load early in case you add API-based embeddings later)
load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Path to the PDF document (place your PDF here before running)
DOCUMENTS_DIR = "documents"
PDF_FILENAME = "HBKU_policy.pdf"
PDF_PATH = os.path.join(DOCUMENTS_DIR, PDF_FILENAME)

# Folder where Chroma will persist the vector database
CHROMA_DB_DIR = "chroma_db"

# Collection name inside Chroma (like a table name)
COLLECTION_NAME = "hbku_policy"

# Free local embedding model from HuggingFace (no API key needed)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Chunk settings: how to split the PDF text
CHUNK_SIZE = 900        # Max characters per chunk
CHUNK_OVERLAP = 150     # Characters shared between adjacent chunks (for context continuity)


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def create_embeddings():
    """Load PDF, split into chunks, embed, and store in Chroma."""

    # --- Step 0: Verify the PDF exists ---
    if not os.path.exists(PDF_PATH):
        print(f"\n[ERROR] PDF not found: '{PDF_PATH}'")
        print(f"  Please copy your PDF into the '{DOCUMENTS_DIR}/' folder")
        print(f"  and rename it to '{PDF_FILENAME}'.")
        print(f"\n  Tip: There is already an 'HBKU Intellectual Property Policy.pdf'")
        print(f"  in the parent folder — just copy and rename it.")
        return

    print("\n" + "=" * 60)
    print("  HBKU Policy - Embedding Creation")
    print("=" * 60)

    # --- Step 1: Load the PDF ---
    # PyPDFLoader reads each page separately and preserves metadata:
    #   - metadata["source"] = file path
    #   - metadata["page"]   = 0-based page index
    print(f"\n[1/4] Loading PDF: {PDF_PATH}")
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()
    print(f"      Pages loaded: {len(pages)}")

    # --- Step 2: Split pages into overlapping chunks ---
    # RecursiveCharacterTextSplitter tries to split at natural boundaries:
    # paragraphs → lines → words → characters (in that order)
    print(f"\n[2/4] Splitting text into chunks...")
    print(f"      Chunk size: {CHUNK_SIZE} chars | Overlap: {CHUNK_OVERLAP} chars")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(pages)
    print(f"      Total chunks created: {len(chunks)}")

    # Show a quick preview of the first chunk
    if chunks:
        first = chunks[0]
        page_num = first.metadata.get("page", 0) + 1
        preview = first.page_content[:120].replace("\n", " ")
        print(f"\n      Preview of chunk 1 (page {page_num}):")
        print(f"      \"{preview}...\"")

    # --- Step 3: Load the HuggingFace embedding model ---
    # This runs entirely on your local machine — no API key required.
    # First run will download the model (~90 MB). Subsequent runs use the cache.
    print(f"\n[3/4] Loading embedding model: {EMBEDDING_MODEL_NAME}")
    print(f"      (First run downloads ~90 MB — please wait...)")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},             # Use "cuda" if you have an NVIDIA GPU
        encode_kwargs={"normalize_embeddings": True} # Normalize for cosine similarity
    )
    print(f"      Embedding model loaded.")

    # --- Step 4: Create Chroma vector database and store all chunks ---
    # Chroma.from_documents() embeds every chunk and saves them to disk.
    # This is the slowest step — it runs the embedding model on all chunks.
    print(f"\n[4/4] Embedding chunks and storing in Chroma DB...")
    print(f"      Database folder: '{CHROMA_DB_DIR}/'")
    print(f"      (This may take 1–3 minutes depending on PDF size...)")

    os.makedirs(CHROMA_DB_DIR, exist_ok=True)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_DIR,
        collection_name=COLLECTION_NAME
    )

    # --- Done ---
    print("\n" + "=" * 60)
    print("  DONE! Embeddings created and saved.")
    print("=" * 60)
    print(f"\n  Summary:")
    print(f"    PDF file      : {PDF_FILENAME}")
    print(f"    Pages         : {len(pages)}")
    print(f"    Chunks stored : {len(chunks)}")
    print(f"    Embedding model: {EMBEDDING_MODEL_NAME}")
    print(f"    Database saved : {CHROMA_DB_DIR}/")
    print(f"\n  You can now run:  python chatbot.py")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    create_embeddings()

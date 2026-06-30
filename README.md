# HBKU Policy RAG Chatbot

A local RAG (Retrieval-Augmented Generation) chatbot that answers questions about an HBKU policy PDF using LangChain, a local HuggingFace embedding model, a Chroma vector database, and Claude as the LLM.

---

## How It Works

```
INGESTION (run once)
PDF → PyPDFLoader → RecursiveCharacterTextSplitter → HuggingFace Embeddings → Chroma DB

QUERY (run every session)
Your question → embed question → Chroma similarity search → top 4 chunks → Claude → cited answer
```

---

## Project Structure

```
rag_hbku_policy_chatbot/
├── create_embeddings.py   # Step 1: ingest PDF and build the vector database
├── chatbot.py             # Step 2: interactive chatbot using the database
├── requirements.txt       # Python dependencies
├── .env.example           # Template for your API key
├── .env                   # Your actual API key (create this — do not commit)
├── documents/
│   └── HBKU_policy.pdf    # Place your PDF here before running Step 1
└── chroma_db/             # Auto-created by create_embeddings.py
```

---

## Setup (one time)

### 1. Place the PDF

Copy your HBKU policy PDF into the `documents/` folder and rename it:

```
documents/HBKU_policy.pdf
```

> **Tip:** There is already an `HBKU Intellectual Property Policy.pdf` in the parent folder.  
> Just copy it into `documents/` and rename it to `HBKU_policy.pdf`.

### 2. Create your `.env` file

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder with your real Anthropic API key:

```
ANTHROPIC_API_KEY=sk-ant-xxxxxxxxxxxx
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> The HuggingFace embedding model (`all-MiniLM-L6-v2`, ~90 MB) will be downloaded automatically on first run.

---

## Usage

### Step 1 — Build the vector database (run once)

```bash
python create_embeddings.py
```

This will:
- Load `documents/HBKU_policy.pdf`
- Split it into ~900-character overlapping chunks
- Embed all chunks using `sentence-transformers/all-MiniLM-L6-v2` (runs locally, free)
- Save everything to `chroma_db/`

You only need to run this again if you update the PDF.

### Step 2 — Start the chatbot

```bash
python chatbot.py
```

Type your questions at the prompt. The chatbot will:
1. Search the Chroma database for the 4 most relevant chunks
2. Print those chunks (debug view) so you can see what was found
3. Send the chunks + your question to Claude
4. Print Claude's answer with source citations (page numbers)

Type `quit` or `exit` to stop.

---

## Example Session

```
Your question: What is the university's policy on intellectual property ownership?

DEBUG: Top 4 chunks retrieved from Chroma
  Chunk 1  |  HBKU_policy.pdf  |  Page 5
  "...all intellectual property created by employees in the course of their employment..."
  ...

ANSWER:
==============================
According to the HBKU Intellectual Property Policy, all intellectual property
created by employees during the course of their employment belongs to the university...

Source: HBKU_policy.pdf, page 5
Source: HBKU_policy.pdf, page 7
```

---

## Configuration

You can change these values at the top of each script:

| Setting | File | Default | Description |
|---------|------|---------|-------------|
| `CHUNK_SIZE` | `create_embeddings.py` | 900 | Max characters per chunk |
| `CHUNK_OVERLAP` | `create_embeddings.py` | 150 | Overlap between chunks |
| `TOP_K` | `chatbot.py` | 4 | Chunks retrieved per question |
| `CLAUDE_MODEL` | `chatbot.py` | `claude-sonnet-4-6` | Claude model to use |
| `TEMPERATURE` | `chatbot.py` | 0 | 0 = factual, 1 = creative |

---

## Tech Stack

| Component | Library | Notes |
|-----------|---------|-------|
| PDF loading | `langchain-community` PyPDFLoader | Preserves page metadata |
| Text splitting | `langchain-text-splitters` | RecursiveCharacterTextSplitter |
| Embeddings | `langchain-huggingface` + `sentence-transformers` | Runs locally, no API key |
| Vector database | `langchain-chroma` + `chromadb` | Persisted to disk |
| LLM | `langchain-anthropic` ChatAnthropic | Claude via Anthropic API |
| Env management | `python-dotenv` | Reads `.env` file |

---

## Troubleshooting

**`PDF not found` error**  
→ Make sure `documents/HBKU_policy.pdf` exists.

**`Chroma database not found` error**  
→ Run `create_embeddings.py` first.

**`ANTHROPIC_API_KEY not found` error**  
→ Create a `.env` file from `.env.example` and add your key.

**`I could not find this information` response**  
→ The answer is not in the PDF, or the chunks retrieved were not relevant enough. Try rephrasing.

# Simple RAG Academic Assistant (Free, No API Tokens)

A lightweight academic assistant that answers questions from your notes using retrieval-augmented generation principles, without paid APIs.

## Features

- Semantic search over academic content using lightweight TF-IDF style scoring
- Context-based extractive answers built from the most relevant sentences
- FastAPI endpoints for ingestion and Q&A
- Source chunk citations returned with each answer

## Tech Stack

- Python + FastAPI
- Pure Python lexical retrieval (no heavy ML runtime)
- Extractive answer generation (no external API)

## Project Structure

```
rag/
  app/
    config.py
    llm.py
    main.py
    models.py
    rag.py
  data/
    academic_notes.txt
  .env.example
  requirements.txt
  README.md
```

## Setup

1. Create and activate virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Configure environment variables:

```powershell
copy .env.example .env
```

No API key is needed.

4. Run the API:

```powershell
uvicorn app.main:app --reload
```

The server starts at `http://127.0.0.1:8000`.

## API Usage

### 1) Ask a question

```powershell
curl -X POST "http://127.0.0.1:8000/ask" `
  -H "Content-Type: application/json" `
  -d '{"question":"What is overfitting in machine learning?"}'
```

### 2) Add your own academic content

```powershell
curl -X POST "http://127.0.0.1:8000/ingest" `
  -H "Content-Type: application/json" `
  -d '{"documents":[{"source":"dbms_notes","text":"Normalization reduces redundancy in relational databases."}]}'
```

## Notes

- On startup, the app auto-indexes `data/academic_notes.txt`.
- If no documents are indexed, `/ask` returns an error asking you to ingest first.
- This version is intentionally simple and free: no paid tokens, no model downloads, and low RAM usage.
- For production, replace in-memory indexing with a vector database (FAISS, Chroma, or Pinecone).

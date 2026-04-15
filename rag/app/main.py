from pathlib import Path

from fastapi import FastAPI, HTTPException

from app.config import settings
from app.llm import generate_answer
from app.models import AskRequest, AskResponse, IngestRequest, IngestResponse
from app.rag import RAGEngine

app = FastAPI(title="RAG-Based AI Teaching Assistant", version="1.0.0")

rag_engine = RAGEngine()


def _bootstrap_knowledge_base() -> None:
    kb_file = Path("data/academic_notes.txt")
    if not kb_file.exists():
        return
    text = kb_file.read_text(encoding="utf-8")
    rag_engine.ingest_documents([{"source": "academic_notes", "text": text}])


@app.on_event("startup")
def startup_event() -> None:
    _bootstrap_knowledge_base()


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "RAG-Based AI Teaching Assistant"}


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest) -> IngestResponse:
    docs = [{"source": d.source, "text": d.text} for d in payload.documents]
    indexed = rag_engine.ingest_documents(docs)
    return IngestResponse(indexed_chunks=indexed)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    top_k = payload.top_k or settings.top_k
    retrieved = rag_engine.retrieve(payload.question, top_k=top_k)
    if not retrieved:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Use /ingest first.")

    answer = generate_answer(question=payload.question, chunks=retrieved)
    return AskResponse(answer=answer, sources=retrieved)

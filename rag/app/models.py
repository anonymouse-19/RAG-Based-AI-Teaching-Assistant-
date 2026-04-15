from typing import List

from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    score: float


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int | None = None


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]


class IngestDocument(BaseModel):
    source: str
    text: str = Field(..., min_length=20)


class IngestRequest(BaseModel):
    documents: List[IngestDocument]


class IngestResponse(BaseModel):
    indexed_chunks: int

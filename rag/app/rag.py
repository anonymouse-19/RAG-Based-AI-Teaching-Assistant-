from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List

from app.models import SourceChunk


@dataclass
class IndexedChunk:
    chunk_id: str
    source: str
    text: str
    term_freq: dict[str, float]
    norm: float


class RAGEngine:
    def __init__(self) -> None:
        self._chunks: List[IndexedChunk] = []
        self._doc_freq: dict[str, int] = {}

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    @staticmethod
    def _term_frequency(tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        total = float(len(tokens))
        return {token: count / total for token, count in counts.items()}

    @staticmethod
    def _vector_norm(vector: dict[str, float]) -> float:
        if not vector:
            return 0.0
        return math.sqrt(sum(value * value for value in vector.values()))

    def _idf(self, token: str) -> float:
        # Smooth IDF to avoid divide-by-zero when corpus is still small.
        n_docs = max(len(self._chunks), 1)
        df = self._doc_freq.get(token, 0)
        return math.log((1 + n_docs) / (1 + df)) + 1.0

    def _weighted_query(self, question: str) -> tuple[dict[str, float], float]:
        tf = self._term_frequency(self._tokenize(question))
        weighted = {token: value * self._idf(token) for token, value in tf.items()}
        return weighted, self._vector_norm(weighted)

    def _similarity(self, query_vec: dict[str, float], query_norm: float, chunk: IndexedChunk) -> float:
        if query_norm == 0.0 or chunk.norm == 0.0:
            return 0.0
        dot = 0.0
        for token, q_val in query_vec.items():
            c_val = chunk.term_freq.get(token)
            if c_val:
                dot += q_val * c_val
        return dot / (query_norm * chunk.norm)

    @staticmethod
    def _chunk_text(text: str, size: int = 700, overlap: int = 120) -> List[str]:
        chunks: List[str] = []
        start = 0
        cleaned = " ".join(text.split())

        while start < len(cleaned):
            end = min(start + size, len(cleaned))
            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == len(cleaned):
                break
            start = end - overlap

        return chunks

    def ingest_documents(self, documents: List[Dict[str, str]]) -> int:
        rows: List[tuple[str, str, str, dict[str, float], float]] = []
        for doc in documents:
            source = doc["source"]
            for i, chunk in enumerate(self._chunk_text(doc["text"])):
                tokens = self._tokenize(chunk)
                tf = self._term_frequency(tokens)
                norm = self._vector_norm(tf)
                rows.append((f"{source}-{i}", source, chunk, tf, norm))

        if not rows:
            return 0

        for _, _, _, tf, _ in rows:
            for token in tf.keys():
                self._doc_freq[token] = self._doc_freq.get(token, 0) + 1

        for chunk_id, source, text, tf, norm in rows:
            self._chunks.append(
                IndexedChunk(
                    chunk_id=chunk_id,
                    source=source,
                    text=text,
                    term_freq=tf,
                    norm=norm,
                )
            )

        return len(rows)

    def retrieve(self, question: str, top_k: int) -> List[SourceChunk]:
        if not self._chunks:
            return []

        query_vec, query_norm = self._weighted_query(question)

        scored: List[SourceChunk] = []
        for chunk in self._chunks:
            score = self._similarity(query_vec, query_norm, chunk)
            scored.append(
                SourceChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source=chunk.source,
                    score=round(score, 4),
                )
            )

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

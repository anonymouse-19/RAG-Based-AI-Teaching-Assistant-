import re
from typing import List

from app.config import settings
from app.models import SourceChunk


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9]+", text.lower()))


def _best_sentences(question: str, chunks: List[SourceChunk], limit: int = 3) -> list[str]:
    q_tokens = _tokenize(question)
    candidates: list[tuple[float, str]] = []

    for chunk in chunks:
        # Split on sentence boundaries and keep short, readable spans.
        parts = re.split(r"(?<=[.!?])\s+", chunk.text)
        for sentence in parts:
            cleaned = sentence.strip()
            if len(cleaned) < 30:
                continue
            s_tokens = _tokenize(cleaned)
            overlap = len(q_tokens.intersection(s_tokens))
            if overlap == 0:
                continue
            score = overlap + chunk.score
            candidates.append((score, cleaned))

    candidates.sort(key=lambda item: item[0], reverse=True)

    picked: list[str] = []
    seen: set[str] = set()
    for _, sentence in candidates:
        if sentence in seen:
            continue
        seen.add(sentence)
        picked.append(sentence)
        if len(picked) >= limit:
            break
    return picked


def generate_answer(question: str, chunks: List[SourceChunk]) -> str:
    lines = _best_sentences(question, chunks, limit=3)
    if not lines:
        return (
            "I could not find enough relevant information in the indexed notes to answer this clearly. "
            "Please ingest more focused material for this topic."
        )

    intro = "Based on the indexed notes, here is the most relevant answer:"
    body = " ".join(lines)
    return f"{intro} {body}"[: settings.max_answer_chars]

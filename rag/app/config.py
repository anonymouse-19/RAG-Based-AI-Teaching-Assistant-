import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    top_k: int
    max_answer_chars: int


settings = Settings(
    top_k=int(os.getenv("TOP_K", "4")),
    max_answer_chars=int(os.getenv("MAX_ANSWER_CHARS", "1200")),
)

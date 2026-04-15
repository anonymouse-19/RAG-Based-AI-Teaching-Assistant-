from __future__ import annotations

import argparse
import math
import pickle
import re
from pathlib import Path
from typing import Iterable

DEFAULT_MODEL_PATH = Path("model/spam_nb.pkl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict spam/ham from a text message")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Trained model path")
    parser.add_argument("--text", type=str, required=True, help="Message text to classify")
    return parser.parse_args()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def score_label(model: dict, tokens: Iterable[str], label: str) -> float:
    class_counts = model["class_counts"]
    total_docs = model["total_docs"]
    token_counts = model["token_counts"][label]
    total_tokens = model["total_tokens"][label]
    vocab_size = max(len(model["vocab"]), 1)

    prior = class_counts.get(label, 0) / max(total_docs, 1)
    log_prob = math.log(max(prior, 1e-12))

    for token in tokens:
        count = token_counts.get(token, 0)
        prob = (count + 1.0) / (total_tokens + vocab_size)
        log_prob += math.log(prob)

    return log_prob


def predict_with_prob(model: dict, text: str) -> tuple[str, dict[str, float]]:
    tokens = tokenize(text)
    ham_score = score_label(model, tokens, "ham")
    spam_score = score_label(model, tokens, "spam")

    # Convert log-scores into normalized probabilities (softmax for two classes).
    max_score = max(ham_score, spam_score)
    ham_exp = math.exp(ham_score - max_score)
    spam_exp = math.exp(spam_score - max_score)
    denom = ham_exp + spam_exp
    probs = {
        "ham": ham_exp / denom,
        "spam": spam_exp / denom,
    }
    label = "spam" if probs["spam"] > probs["ham"] else "ham"
    return label, probs


def main() -> None:
    args = parse_args()

    if not args.model.exists():
        raise FileNotFoundError(
            f"Model file not found at {args.model}. Run training first."
        )

    with args.model.open("rb") as file:
        model = pickle.load(file)
    label, score_map = predict_with_prob(model, args.text)

    print("Prediction:", label)
    print("Probabilities:", score_map)


if __name__ == "__main__":
    main()

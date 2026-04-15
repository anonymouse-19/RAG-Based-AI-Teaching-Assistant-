from __future__ import annotations

import argparse
import csv
import math
import pickle
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


DEFAULT_DATA_PATH = Path("data/sample_messages.csv")
DEFAULT_MODEL_PATH = Path("model/spam_nb.pkl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a spam classifier with TF-IDF + Naive Bayes")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to CSV dataset")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Output model file path")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    return parser.parse_args()


def load_dataset(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Add a CSV with columns: label,text"
        )

    rows: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"label", "text"}.issubset(reader.fieldnames):
            raise ValueError("Dataset must contain columns: label,text")

        for row in reader:
            label = (row.get("label") or "").strip().lower()
            text = (row.get("text") or "").strip()
            if label in {"ham", "spam"} and text:
                rows.append((label, text))

    if not rows:
        raise ValueError("Dataset is empty after cleaning. Check input data.")

    return rows


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def split_train_test(
    rows: list[tuple[str, str]], test_size: float, random_state: int
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    grouped: dict[str, list[tuple[str, str]]] = {"ham": [], "spam": []}
    for label, text in rows:
        grouped[label].append((label, text))

    rng = random.Random(random_state)
    train: list[tuple[str, str]] = []
    test: list[tuple[str, str]] = []

    for label_rows in grouped.values():
        rng.shuffle(label_rows)
        n_test = max(1, int(len(label_rows) * test_size)) if len(label_rows) > 1 else 0
        test.extend(label_rows[:n_test])
        train.extend(label_rows[n_test:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def train_model(rows: list[tuple[str, str]]) -> dict:
    class_counts = Counter(label for label, _ in rows)
    total_docs = len(rows)

    token_counts: dict[str, Counter[str]] = {"ham": Counter(), "spam": Counter()}
    total_tokens: dict[str, int] = {"ham": 0, "spam": 0}
    vocab: set[str] = set()

    for label, text in rows:
        tokens = tokenize(text)
        token_counts[label].update(tokens)
        total_tokens[label] += len(tokens)
        vocab.update(tokens)

    return {
        "class_counts": dict(class_counts),
        "total_docs": total_docs,
        "token_counts": {label: dict(counter) for label, counter in token_counts.items()},
        "total_tokens": total_tokens,
        "vocab": sorted(vocab),
    }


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
        # Laplace smoothing for unseen tokens.
        prob = (count + 1.0) / (total_tokens + vocab_size)
        log_prob += math.log(prob)

    return log_prob


def predict_one(model: dict, text: str) -> str:
    tokens = tokenize(text)
    ham_score = score_label(model, tokens, "ham")
    spam_score = score_label(model, tokens, "spam")
    return "spam" if spam_score > ham_score else "ham"


def evaluate(rows: list[tuple[str, str]], model: dict) -> tuple[float, dict[str, dict[str, int]]]:
    matrix = {
        "ham": {"ham": 0, "spam": 0},
        "spam": {"ham": 0, "spam": 0},
    }
    correct = 0
    for actual, text in rows:
        pred = predict_one(model, text)
        matrix[actual][pred] += 1
        if pred == actual:
            correct += 1

    accuracy = correct / max(len(rows), 1)
    return accuracy, matrix


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def print_report(matrix: dict[str, dict[str, int]]) -> None:
    ham_tp = matrix["ham"]["ham"]
    ham_fp = matrix["spam"]["ham"]
    ham_fn = matrix["ham"]["spam"]

    spam_tp = matrix["spam"]["spam"]
    spam_fp = matrix["ham"]["spam"]
    spam_fn = matrix["spam"]["ham"]

    ham_p, ham_r, ham_f1 = _prf(ham_tp, ham_fp, ham_fn)
    spam_p, spam_r, spam_f1 = _prf(spam_tp, spam_fp, spam_fn)

    print("\nClassification Report:")
    print("label  precision  recall  f1-score")
    print(f"ham    {ham_p:0.4f}     {ham_r:0.4f}  {ham_f1:0.4f}")
    print(f"spam   {spam_p:0.4f}     {spam_r:0.4f}  {spam_f1:0.4f}")


def main() -> None:
    args = parse_args()
    rows = load_dataset(args.data)

    train_rows, test_rows = split_train_test(
        rows=rows,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    if not train_rows:
        raise ValueError("Not enough data to train. Add more rows in the dataset.")

    model = train_model(train_rows)
    acc, matrix = evaluate(test_rows, model)

    print("=== Model Evaluation ===")
    print(f"Accuracy: {acc:.4f}")
    print_report(matrix)
    print("Confusion Matrix [ham, spam]:")
    print([[matrix["ham"]["ham"], matrix["ham"]["spam"]], [matrix["spam"]["ham"], matrix["spam"]["spam"]]])

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    with args.model_out.open("wb") as file:
        pickle.dump(model, file)
    print(f"\nSaved model to: {args.model_out}")


if __name__ == "__main__":
    main()

"""Metrics shared by full RAGOps evaluations and comparisons."""

from __future__ import annotations

import math
import random
import re
from statistics import mean
from typing import Any

from .run_eval import recall_at_k


def cosine(left: list[float], right: list[float]) -> float:
    left_norm = math.hypot(*left)
    right_norm = math.hypot(*right)
    if not (math.isfinite(left_norm) and math.isfinite(right_norm)
            and left_norm > 0 and right_norm > 0):
        raise ValueError("Cosine similarity requires finite nonzero vectors")
    dot = math.fsum(a * b for a, b in zip(left, right, strict=True))
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))


def ranking(relevant: list[dict], retrieved: list[dict]) -> dict[str, float]:
    # A page contributes gain only at its first appearance in the ranking.
    targets = {(ref["source"], ref["page"]) for ref in relevant}
    target_count = len(targets)
    hits = []
    for rank, chunk in enumerate(retrieved, start=1):
        target = (chunk["source"], chunk["page"])
        if target in targets:
            hits.append(rank)
            targets.remove(target)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(5, target_count) + 1))
    return {
        "recall_at_3": recall_at_k(relevant, retrieved, 3) or 0.0,
        "recall_at_5": recall_at_k(relevant, retrieved, 5) or 0.0,
        "mrr": 1 / hits[0] if hits else 0.0,
        "ndcg_at_5": sum(1 / math.log2(rank + 1) for rank in hits if rank <= 5) / ideal if ideal else 0.0,
    }


def average_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def percentile(samples: list[float], quantile: float) -> float:
    values = sorted(samples)
    index = (len(values) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    return values[lower] + (values[upper] - values[lower]) * (index - lower)


def add_typo(question: str, random_source: random.Random) -> str:
    words = list(re.finditer(r"\b[a-zA-Z]{5,}\b", question))
    swaps = [
        word.start() + offset
        for word in words if not word.group().isupper()
        for offset in range(1, len(word.group()) - 2)
        if word.group()[offset] != word.group()[offset + 1]
    ]
    if not swaps:
        letters = [index for index, char in enumerate(question) if char.isalnum()]
        at = random_source.choice(letters) if letters else 0
        replacement = "z" if question[at].casefold() != "z" else "x"
        return question[:at] + replacement + question[at + 1:]
    at = random_source.choice(swaps)
    return question[:at] + question[at + 1] + question[at] + question[at + 2:]


def numeric_delta(before: Any, after: Any) -> Any:
    """Return after minus before, preserving nested metric groups and missing values."""
    if isinstance(before, dict) and isinstance(after, dict):
        return {key: numeric_delta(before[key], after.get(key)) for key in before}
    if type(before) in (int, float) and type(after) in (int, float):
        return after - before
    return None

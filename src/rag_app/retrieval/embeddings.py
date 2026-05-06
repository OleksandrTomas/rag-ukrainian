from __future__ import annotations

import math
import re


TOKEN_PATTERN = re.compile(r"[A-Za-zА-Яа-яІіЇїЄєҐґ0-9_']+")


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


class HashingDenseEmbedder:
    """
    Lightweight deterministic embedding fallback.
    This keeps the project runnable before multilingual-e5 is integrated.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = tokenize(text)
        if not tokens:
            return vector

        for token in tokens:
            idx = hash(token) % self.dimensions
            vector[idx] += 1.0

        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class SparseVectorizer:
    """Simple term-frequency sparse representation."""

    def vectorize(self, text: str) -> dict[str, float]:
        counts: dict[str, float] = {}
        for token in tokenize(text):
            counts[token] = counts.get(token, 0.0) + 1.0
        total = sum(counts.values()) or 1.0
        return {token: count / total for token, count in counts.items()}


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(l * r for l, r in zip(left, right, strict=False))


def sparse_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    common = set(left).intersection(right)
    return sum(left[token] * right[token] for token in common)

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class BM25Stats:
    total_docs: int = 0
    total_doc_length: int = 0
    doc_freqs: Counter[str] = field(default_factory=Counter)

    @property
    def avg_doc_length(self) -> float:
        if self.total_docs <= 0:
            return 0.0
        return self.total_doc_length / self.total_docs

    def add_document(self, term_counts: dict[str, float]) -> None:
        doc_length = int(sum(term_counts.values()))
        self.total_docs += 1
        self.total_doc_length += doc_length
        for term in term_counts:
            self.doc_freqs[term] += 1

    def add_documents(self, docs: list[dict[str, float]]) -> None:
        for doc in docs:
            self.add_document(doc)

    def to_dict(self) -> dict[str, object]:
        return {
            "total_docs": self.total_docs,
            "total_doc_length": self.total_doc_length,
            "doc_freqs": dict(self.doc_freqs),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "BM25Stats":
        return cls(
            total_docs=int(payload.get("total_docs", 0) or 0),
            total_doc_length=int(payload.get("total_doc_length", 0) or 0),
            doc_freqs=Counter({str(key): int(value) for key, value in dict(payload.get("doc_freqs", {})).items()}),
        )


class BM25StatsStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> BM25Stats:
        if not self.path.exists():
            return BM25Stats()
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return BM25Stats.from_dict(payload)

    def save(self, stats: BM25Stats) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(stats.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def bm25_score(
    query_terms: dict[str, float],
    doc_terms: dict[str, float],
    stats: BM25Stats,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    if not query_terms or not doc_terms or stats.total_docs <= 0:
        return 0.0

    doc_length = sum(doc_terms.values()) or 0.0
    avg_doc_length = stats.avg_doc_length or 1.0

    score = 0.0
    for term, query_weight in query_terms.items():
        doc_tf = doc_terms.get(term, 0.0)
        if doc_tf <= 0.0:
            continue

        doc_freq = stats.doc_freqs.get(term, 0)
        idf = math.log(1.0 + (stats.total_docs - doc_freq + 0.5) / (doc_freq + 0.5))
        denominator = doc_tf + k1 * (1.0 - b + b * (doc_length / avg_doc_length))
        score += float(query_weight) * idf * ((doc_tf * (k1 + 1.0)) / denominator)

    return score

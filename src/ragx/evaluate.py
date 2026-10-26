"""Retrieval evaluation: does the right chunk come back, and how high?

Each line of the eval file is {"question": ..., "doc": ..., "must_contain": ...}.
A retrieved chunk counts as relevant when it comes from `doc` and contains the
`must_contain` phrase, which keeps labels valid even if chunk sizes change.

Metrics:
* recall@k — fraction of questions with a relevant chunk in the top k
* MRR      — mean of 1/rank of the first relevant chunk (0 if not found)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ragx.chunking import Chunk
from ragx.index import MODES, Index, Mode


@dataclass(frozen=True)
class Example:
    question: str
    doc: str
    must_contain: str

    def is_relevant(self, chunk: Chunk) -> bool:
        return chunk.doc == self.doc and self.must_contain.lower() in chunk.text.lower()


def load_examples(path: str | Path) -> list[Example]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [Example(**json.loads(line)) for line in lines if line.strip()]


def evaluate(index: Index, examples: list[Example], mode: Mode, ks: tuple[int, ...] = (1, 3, 5)) -> dict:
    depth = max(ks)
    first_ranks: list[int | None] = []
    for ex in examples:
        hits = index.search(ex.question, k=depth, mode=mode)
        rank = next((r for r, h in enumerate(hits, 1) if ex.is_relevant(h.chunk)), None)
        first_ranks.append(rank)
    n = len(examples)
    metrics = {f"recall@{k}": sum(r is not None and r <= k for r in first_ranks) / n for k in ks}
    metrics["mrr"] = sum(1 / r for r in first_ranks if r) / n
    return metrics


def evaluate_all(index: Index, examples: list[Example]) -> dict[str, dict]:
    return {mode: evaluate(index, examples, mode) for mode in MODES}

"""The searchable index: chunks + both retrievers, with JSON persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ragx.chunking import Chunk
from ragx.retrievers import BM25, LSA, reciprocal_rank_fusion

Mode = Literal["bm25", "lsa", "hybrid"]
MODES: tuple[Mode, ...] = ("bm25", "lsa", "hybrid")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Index:
    def __init__(self, chunks: list[Chunk], lsa_dims: int = 64):
        if not chunks:
            raise ValueError("cannot build an index from zero chunks")
        self.chunks = chunks
        self.lsa_dims = lsa_dims
        # Index the heading path too: titles are dense with useful keywords.
        texts = [f"{c.title}\n{c.text}" for c in chunks]
        self.bm25 = BM25().fit(texts)
        self.lsa = LSA(dims=lsa_dims).fit(texts)

    def search(self, query: str, k: int = 5, mode: Mode = "hybrid") -> list[Hit]:
        if mode == "bm25":
            scores = self.bm25.scores(query)
        elif mode == "lsa":
            scores = self.lsa.scores(query)
        elif mode == "hybrid":
            scores = reciprocal_rank_fusion([self.bm25.scores(query), self.lsa.scores(query)])
        else:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        top = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]

    # Both retrievers are cheap to rebuild, so only the chunks are persisted;
    # loading refits them, which keeps the on-disk format trivially inspectable.
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"lsa_dims": self.lsa_dims, "chunks": [c.to_dict() for c in self.chunks]}
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Index":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Chunk(**c) for c in payload["chunks"]], lsa_dims=payload["lsa_dims"])

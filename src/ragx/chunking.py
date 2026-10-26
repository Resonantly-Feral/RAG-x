"""Turn Markdown documents into retrievable chunks.

Chunks follow the document's own structure: each heading starts a new section,
and the heading path ("Handbook > Leave > Parental leave") is kept with the
chunk so retrieval and citations both know where the text came from. Sections
that are too long are packed paragraph-by-paragraph, carrying the last
paragraph over as overlap so an answer that straddles a boundary is not lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str        # stable id: "<doc>#<n>"
    doc: str       # source file name
    title: str     # heading path, e.g. "Handbook > Leave"
    text: str

    def to_dict(self) -> dict:
        return {"id": self.id, "doc": self.doc, "title": self.title, "text": self.text}


def _sections(markdown: str) -> list[tuple[list[str], str]]:
    """Split Markdown into (heading_path, body) pairs."""
    path: list[str] = []
    body: list[str] = []
    out: list[tuple[list[str], str]] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            out.append((list(path), text))
        body.clear()

    for line in markdown.splitlines():
        m = HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2)]
        else:
            body.append(line)
    flush()
    return out


def _pack(paragraphs: list[str], max_chars: int) -> list[str]:
    """Greedily pack paragraphs into pieces of at most ~max_chars, with one paragraph of overlap."""
    pieces: list[str] = []
    current: list[str] = []
    for para in paragraphs:
        if current and sum(len(p) for p in current) + len(para) > max_chars:
            pieces.append("\n\n".join(current))
            current = current[-1:]  # overlap: carry the last paragraph forward
        current.append(para)
    if current:
        pieces.append("\n\n".join(current))
    return pieces


def chunk_markdown(markdown: str, doc: str, max_chars: int = 900) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path, body in _sections(markdown):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        title = " > ".join(path) or doc
        for piece in _pack(paragraphs, max_chars):
            chunks.append(Chunk(id=f"{doc}#{len(chunks)}", doc=doc, title=title, text=piece))
    return chunks


def load_corpus(directory: str | Path, max_chars: int = 900) -> list[Chunk]:
    """Chunk every .md / .txt file under a directory, in a deterministic order."""
    root = Path(directory)
    chunks: list[Chunk] = []
    for file in sorted(root.rglob("*")):
        if file.suffix.lower() in {".md", ".txt"} and file.is_file():
            doc = file.relative_to(root).as_posix()
            chunks.extend(chunk_markdown(file.read_text(encoding="utf-8"), doc, max_chars))
    return chunks

"""Answer a question from retrieved chunks with Claude, with native citations.

Retrieved chunks are sent as `search_result` content blocks with citations
enabled, so the API itself ties each sentence of the answer back to the exact
chunk it came from. No regex-parsing of "[1]" markers needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import anthropic

from ragx.index import Hit

MODEL = "claude-opus-5-5"

SYSTEM = """You answer questions using only the search results provided in the user's message.
Ground every claim in those results. If they do not contain the answer, say plainly that the
documents don't cover it rather than guessing or using outside knowledge. Be concise."""


@dataclass
class Citation:
    source: str
    title: str
    cited_text: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False


def build_content(question: str, hits: list[Hit]) -> list[dict]:
    blocks: list[dict] = [
        {
            "type": "search_result",
            "source": hit.chunk.id,
            "title": hit.chunk.title,
            "content": [{"type": "text", "text": hit.chunk.text}],
            "citations": {"enabled": True},
        }
        for hit in hits
    ]
    blocks.append({"type": "text", "text": question})
    return blocks


def answer(
    question: str,
    hits: list[Hit],
    client: anthropic.Anthropic | None = None,
    model: str = MODEL,
) -> Answer:
    client = client or anthropic.Anthropic()
    response = client.beta.messages.create(
        model=model,
        max_tokens=4096,
        system=SYSTEM,
        output_config={"effort": "low"},  # short grounded Q&A doesn't need deep reasoning
        # If a safety classifier declines, let the API re-run on its recommended fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": build_content(question, hits)}],
    )
    if response.stop_reason == "refusal":
        return Answer(text="The model declined to answer this question.", refused=True)

    parts: list[str] = []
    citations: list[Citation] = []
    for block in response.content:
        if block.type != "text":
            continue  # thinking blocks etc.
        parts.append(block.text)
        for c in block.citations or []:
            if c.type == "search_result_location":
                citations.append(Citation(c.source, c.title or "", c.cited_text))
    return Answer(text="".join(parts).strip(), citations=citations)

"""Command line: `ragx ingest`, `ragx search`, `ragx ask`, `ragx eval`."""

from __future__ import annotations

import argparse
import sys
import textwrap

from ragx.chunking import load_corpus
from ragx.evaluate import evaluate_all, load_examples
from ragx.index import MODES, Index

DEFAULT_INDEX = "index/index.json"


def _ingest(args: argparse.Namespace) -> None:
    chunks = load_corpus(args.corpus, max_chars=args.max_chars)
    Index(chunks).save(args.index)
    docs = len({c.doc for c in chunks})
    print(f"Indexed {len(chunks)} chunks from {docs} documents -> {args.index}")


def _search(args: argparse.Namespace) -> None:
    for rank, hit in enumerate(Index.load(args.index).search(args.query, args.k, args.mode), 1):
        preview = textwrap.shorten(hit.chunk.text, 160)
        print(f"{rank}. [{hit.chunk.id}] {hit.chunk.title}  (score {hit.score:.3f})\n   {preview}\n")


def _ask(args: argparse.Namespace) -> None:
    from ragx.generate import answer  # imported lazily: only `ask` needs an API key

    hits = Index.load(args.index).search(args.question, args.k, args.mode)
    result = answer(args.question, hits)
    print(result.text)
    if result.citations:
        print("\nSources:")
        seen = set()
        for c in result.citations:
            if c.source not in seen:
                seen.add(c.source)
                print(f"  - {c.source}  ({c.title})")


def _eval(args: argparse.Namespace) -> None:
    index = Index(load_corpus(args.corpus))
    examples = load_examples(args.examples)
    results = evaluate_all(index, examples)
    cols = list(next(iter(results.values())))
    print(f"{len(examples)} questions, {len(index.chunks)} chunks\n")
    print(f"| {'mode':<7}| " + " | ".join(f"{c:>9}" for c in cols) + " |")
    print(f"|{'-' * 8}|" + "|".join("-" * 11 for _ in cols) + "|")
    for mode, metrics in results.items():
        print(f"| {mode:<7}| " + " | ".join(f"{metrics[c]:>9.3f}" for c in cols) + " |")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ragx", description=__doc__)
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("ingest", help="chunk a folder of .md/.txt files and build the index")
    s.add_argument("corpus", nargs="?", default="data/corpus")
    s.add_argument("--index", default=DEFAULT_INDEX)
    s.add_argument("--max-chars", type=int, default=900)
    s.set_defaults(func=_ingest)

    for name, func, arg, helptext in [
        ("search", _search, "query", "show the top-k retrieved chunks (no LLM call)"),
        ("ask", _ask, "question", "retrieve, then answer with Claude using citations"),
    ]:
        s = sub.add_parser(name, help=helptext)
        s.add_argument(arg)
        s.add_argument("-k", type=int, default=5)
        s.add_argument("--mode", choices=MODES, default="hybrid")
        s.add_argument("--index", default=DEFAULT_INDEX)
        s.set_defaults(func=func)

    s = sub.add_parser("eval", help="measure retrieval quality (recall@k, MRR) for every mode")
    s.add_argument("--corpus", default="data/corpus")
    s.add_argument("--examples", default="data/eval.jsonl")
    s.set_defaults(func=_eval)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except FileNotFoundError as e:
        sys.exit(f"error: {e.filename} not found (run `ragx ingest` first?)")


if __name__ == "__main__":
    main()

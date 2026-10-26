# ragx: retrieval-augmented generation from first principles

A small, readable RAG system. It covers chunking, two retrievers written from scratch, rank fusion, citation-grounded answers from Claude, and a retrieval eval that puts numbers on quality.

No vector database, no LangChain. Every step is a few dozen lines of Python and numpy, so you can see what each one does.

```
 documents ──► chunking ──► BM25 index ─┐
  (.md/.txt)   (heading-aware,          ├─► reciprocal rank ──► top-k chunks ──► Claude ──► answer
               with overlap)  LSA index ─┘     fusion                (search_result     + citations
                                                                       blocks)
```

## Quick start

```bash
pip install -e ".[dev]"

ragx ingest data/corpus                      # chunk + index the sample docs
ragx search "I'm having a baby, how much time off do I get?"   # retrieval only, no API key needed
ragx eval                                    # recall@k / MRR for each retrieval mode

export ANTHROPIC_API_KEY=...                 # only needed for `ask`
ragx ask "Can we deploy on a Friday afternoon?"
pytest                                       # 13 tests, all offline
```

The sample corpus in `data/corpus/` is an **invented company** (Driftwood Labs and its product, Tidepool). Since none of it exists in any model's training data, a correct answer has to come from retrieval. That makes it a fair test of grounding.

## How it works

**1. Chunking** (`chunking.py`). Documents are split on Markdown headings. Each chunk keeps its heading path (`Handbook > Leave > Parental leave`), and that path is indexed along with the text. Sections that are too long get packed paragraph by paragraph, and the last paragraph carries over as overlap so a fact sitting on a boundary isn't lost.

**2. Two retrievers** (`retrievers.py`):
- **BM25**: the classic lexical ranking function, implemented directly. It's strong on exact terms like names, numbers and product codes.
- **LSA**: TF-IDF followed by a truncated SVD, giving dense vectors compared by cosine similarity. It's a lightweight semantic retriever that matches on co-occurring vocabulary, with no model download and no GPU needed.

**3. Hybrid fusion.** The two rankings are merged with **Reciprocal Rank Fusion** (`1 / (60 + rank)`), which needs no tuning to make the two retrievers' score scales comparable.

**4. Grounded generation** (`generate.py`). The top chunks go to Claude as `search_result` content blocks with citations turned on. The API returns each sentence of the answer linked to the exact chunk it came from, so there's no prompt-engineered "[1]" markers to parse. The system prompt tells the model to say so when the documents don't contain the answer. Refusals (`stop_reason == "refusal"`) are handled explicitly, and server-side fallbacks are enabled.

**5. Evaluation** (`evaluate.py`, `data/eval.jsonl`). There are 25 labelled questions. A retrieved chunk counts as relevant when it comes from the right document *and* contains a key phrase, so the labels still work if the chunk size changes. Some questions are deliberately paraphrased ("I'm having a baby…" for parental leave, "download as a spreadsheet" for CSV export) to test more than keyword overlap.

## Results

`ragx eval` on the sample corpus (25 questions, 20 chunks):

| mode   | recall@1 | recall@3 | recall@5 |   MRR |
|--------|---------:|---------:|---------:|------:|
| bm25   |    0.920 |    1.000 |    1.000 | 0.960 |
| lsa    |    0.920 |    1.000 |    1.000 | 0.960 |
| hybrid |    0.880 |    1.000 |    1.000 | 0.940 |

**What I changed because of the eval:** the first version had no stemming. Every mode scored recall@5 = 0.96 / MRR ≈ 0.88. The question "What happens when a buoy stops reporting?" missed completely, because the document says "buoys" and "reported". Adding a light suffix-stripping stemmer fixed that and lifted every metric to the numbers above.

**Honest caveats:**
- Hybrid is slightly *worse* than either retriever alone at recall@1 on this corpus. With only 20 chunks and a vocabulary that mostly overlaps, the two retrievers agree, and fusion mainly reshuffles near-ties. Hybrid search pays off on larger, more varied corpora where lexical and semantic signals disagree. This eval set is too small to show that, and I'd rather report it than tune the eval until hybrid wins.
- 25 questions is a small eval. Treat these numbers as a regression guard (the test suite enforces a floor), not as a benchmark.
- The eval measures **retrieval**. Answer quality from the LLM step isn't scored automatically yet (see next steps).

## Project layout

```
src/ragx/
  chunking.py    heading-aware chunking with overlap
  retrievers.py  BM25, LSA, reciprocal rank fusion, tokenizer/stemmer
  index.py       Index: build, search (bm25 | lsa | hybrid), save/load
  generate.py    Claude call with search_result blocks + citations
  evaluate.py    recall@k and MRR
  cli.py         ragx ingest | search | ask | eval
data/corpus/     sample documents (fictional)
data/eval.jsonl  labelled retrieval questions
tests/           offline tests (Claude client is faked)
```

## Next steps

- **Answer-level eval**: use an LLM judge to check that each answer is faithful to its cited chunks, and that the model abstains when the answer isn't in the documents.
- **Neural embeddings**: put a sentence-embedding model behind the same `scores(query)` interface and compare it to LSA in the eval table.
- **Reranking**: a cross-encoder or LLM reranker over the top 20 fused results.
- **Larger corpus** where hybrid retrieval's advantage can actually be measured.

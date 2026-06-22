# time-rag — a time-aware, self-healing RAG

Standard RAG (and tools like NotebookLM) embed every uploaded chunk
independently and retrieve purely by similarity. They have **no concept of time
or version**: upload a document, then upload a v2, and *both* get chunked,
embedded, and surfaced — so the LLM blends stale and current facts. Nothing tells
it that v2 supersedes v1, and the knowledge base is never reconciled.

`time-rag` fixes this. Keep uploading new information and it takes care of
duplicates and contradictions:

- **Document versioning** — a new upload that matches existing material becomes a
  new version; the prior version's chunks are marked superseded as of the new
  document's effective date.
- **Fact-level healing** — it extracts structured claims and, when a new claim
  contradicts an old one ("refund window is 30 days" → "14 days"), invalidates
  the stale claim while keeping unchanged facts current.
- **Temporal retrieval** — queries default to *currently-valid* knowledge but can
  time-travel: "answer as of 2024-03-01".

This is a **hybrid** design (document-level superseding + claim-level conflict
detection) — see [`docs/DESIGN.md`](docs/DESIGN.md) for the full rationale,
data model, and storage-swap path.

## Install

```bash
pip install -e .            # core (numpy, pydantic) — runs fully offline
pip install -e ".[llm]"     # add the Claude backend (set ANTHROPIC_API_KEY)
pip install -e ".[dev]"     # add pytest
```

With no `ANTHROPIC_API_KEY`, claim extraction / conflict classification / answers
fall back to deterministic offline heuristics, so the whole pipeline still runs.
With a key set, they use Claude (`claude-opus-4-8`, adaptive thinking).

## Try it

```bash
python cli.py ingest examples/refund-policy_v1.md
python cli.py ingest examples/refund-policy_v2.md      # 30-day → 14-day window

python cli.py history refund-policy                    # v1 superseded; claims healed
python cli.py query "what is the current refund window?"        # → 14 days, v2 only
python cli.py query "what was the policy?" --as-of 2024-03-01   # → 30 days, v1
```

Ingesting v2 reports the heal:

```
superseded prior version: v1
claims added: 2, invalidated: 1
⚠ refund window/is: '30 days from the date of delivery' → '14 days from the date of delivery' [contradicts]
```

## Test

```bash
pytest          # versioning, temporal retrieval, conflict healing — all offline
```

## Layout

```
time_rag/
  models.py       bitemporal records + LLM output schemas
  store.py        SQLite (temporal/graph) + pluggable VectorIndex
  embeddings.py   HashingEmbedder (default, offline) | SentenceTransformer
  llm.py          ClaudeLLM (real) | RuleBasedLLM (offline fallback)
  versioning.py   logical-document matching + document-level supersede
  claims.py       (re-exported from llm/models — extraction & conflict types)
  ingest.py       parse → chunk → embed → version → supersede → heal claims
  retrieve.py     temporal-filtered vector search + answer
cli.py            ingest / query / history
docs/DESIGN.md    architecture & rationale
```

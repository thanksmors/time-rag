# Design: Time-Aware, Self-Healing RAG

## The problem

Retrieval-augmented generation normally treats every uploaded chunk as an
independent, permanently-true fact. Upload a contract and then its amendment,
upload a policy v1 then v2, and the vector store now contains both. At query
time, similarity search happily returns chunks from *both*, and the LLM blends
them — quoting a superseded price next to the current one, or a repealed rule
next to its replacement. The system has no representation of:

1. **time** — when a statement became true, or stopped being true;
2. **identity** — that this upload is a *new version* of something it already knows;
3. **contradiction** — that a new statement *replaces* an old one.

A "self-healing" knowledge base needs all three. This document describes a design
that adds them, and the MVP in this repo that implements it.

## Bitemporal core

Every retrievable record (chunk) and every extracted fact (claim) carries two
independent time axes:

| Axis | Fields | Question it answers |
|------|--------|---------------------|
| **Transaction time** | `transaction_time` | When did the system learn this? |
| **Valid time** | `valid_from`, `valid_to` | When is/was this true in the world? |

`valid_to IS NULL` means "still current". Superseding a record never deletes it —
it sets `valid_to` to the moment the replacement takes effect. This is what makes
the store **append-only and auditable**: the old truth is preserved with the
exact interval over which it held, so retrieval can reconstruct the knowledge
base as it stood at any past instant ("time travel").

Querying "valid at instant *T*":

```
valid_from <= T AND (valid_to IS NULL OR valid_to > T)
```

with the common case `T = now` simplifying to `valid_to IS NULL`.

## Two healing mechanisms (why hybrid)

Two failure modes need fixing, and they are *different*:

1. **A whole document is replaced** (policy v1 → v2). Coarse, common, and cheap
   to detect deterministically.
2. **A single fact changes inside an otherwise-similar document** (the window
   went from 30 to 14 days, everything else identical). Fine-grained; invisible
   to document-level logic because most of the document is unchanged.

The design uses **both**, because each catches what the other misses:

### (a) Document-level superseding — deterministic

On ingest, the upload is matched to a *logical document*:

- **by explicit key** first (`key:` front-matter, `--key`, or filename stem with
  a trailing `v2`/`-v2`/`_v2` stripped), then
- **by content similarity** — cosine of the new chunks' embedding centroid
  against each existing document's current-version centroid, above a threshold.

A match creates a new `DocumentVersion`; the prior version's still-current chunks
get `valid_to = new effective_date`, and a `supersedes` edge is recorded. No LLM
needed, no recall risk.

### (b) Claim-level conflict detection — LLM, targeted

Document superseding closes off *prose*, but prose isn't where contradiction is
best reasoned about. So we additionally extract structured claims
`(subject, predicate, object)` from factual content, and for each new claim look
up current claims with the same `(subject, predicate)`. An LLM classifies the
relationship:

| Verdict | Action |
|---------|--------|
| `contradicts` | Close the old claim (`valid_to = new effective_date`), add the new one, record an `invalidates` edge. |
| `refines` | Same as contradicts (the new, more specific value wins). |
| `duplicate` | Fact unchanged — keep the existing claim and its provenance; don't add a copy. |
| `independent` | Unrelated — just add the new claim. |

**Why not claim-only?** A pure claim/entity knowledge graph maximizes
contradiction handling but forces *all* content through extraction into triples.
Narrative, procedures, rationale, and context don't reduce cleanly to triples, so
a claim-only store *regresses general retrieval below baseline RAG* and pays an
extraction pass (with its error rate) on everything. Hybrid keeps full-text
vector recall as the floor and adds claim reconciliation only where facts change
— strictly more coverage than either mechanism alone.

A subtle, desirable consequence: after v2 ingest, a v1 *chunk* can be superseded
(its prose was replaced) while a v1 *claim* it contained stays current (the fact
didn't change). Truth heals at the granularity of the fact, not the paragraph.

## Temporal retrieval

`query(text, as_of=None)`:

1. embed the query;
2. fetch the candidate chunks **valid at `as_of`** (default: now) — this is an
   exact SQL filter, applied *before* ranking;
3. cosine-rank the candidates;
4. assemble provenance (document key, version number, validity interval) for each
   source;
5. answer using only those passages.

Because the validity filter runs first, ranking and filtering can never disagree
— a superseded chunk simply isn't a candidate. `as_of` turns the same machinery
into deterministic time travel.

## Components

```
ingest_text:  parse ─▶ chunk ─▶ embed ─▶ match_document ─▶ supersede_previous
                                          ─▶ store chunks
                                          ─▶ for each chunk: extract_claims
                                                ─▶ classify_conflict vs current
                                                ─▶ invalidate / keep / add
```

| Module | Responsibility |
|--------|----------------|
| `models.py` | Bitemporal dataclasses + Pydantic LLM-output schemas |
| `store.py` | SQLite schema, CRUD, validity queries, recursive-CTE supersede chains; `VectorIndex` abstraction |
| `embeddings.py` | `HashingEmbedder` (default, offline) / `SentenceTransformerEmbedder` |
| `llm.py` | `ClaudeLLM` (real) / `RuleBasedLLM` (offline) behind one `LLM` protocol |
| `versioning.py` | logical-document matching + document-level supersede |
| `claims.py` | re-exports extraction/conflict surface |
| `ingest.py` | the pipeline above |
| `retrieve.py` | temporal-filtered vector search + answer |

## LLM usage

Model `claude-opus-4-8` with `thinking={"type": "adaptive"}` throughout.
Claim extraction and conflict classification use `messages.parse()` with Pydantic
schemas (structured outputs) — no prefill, no deprecated `output_format`. Answers
use `messages.create()`. When `ANTHROPIC_API_KEY` is unset, `RuleBasedLLM`
substitutes deterministic heuristics so the system (and the test suite) run fully
offline; tests inject it for determinism.

## Storage choices and the migration seam

- **Vectors and the graph are different jobs.** Similarity search wants an ANN
  index; versioning/supersede/claim links want relationship traversal. A real
  deployment needs both regardless of vendor.
- **MVP = SQLite + embedded NumPy cosine.** At MVP scale the graph is small and
  supersede chains are shallow (1–3 hops), which SQLite handles with edge tables
  and recursive CTEs. Keeping embeddings in SQLite and ranking with NumPy means
  ranking is *always exactly consistent* with the validity filter and the whole
  thing runs with zero services. (`chromadb` also failed to install in the build
  sandbox due to a system PyYAML conflict, which reinforced this choice.)
- **`VectorIndex` and `Store` are the seams.** A `ChromaVectorIndex` adapter is
  included and auto-selected when `chromadb` is importable. When the graph
  becomes the primary query surface (deep, variable-length traversals like
  "everything transitively affected by retracting this source"), swap the `Store`
  for **Neo4j**; when scale demands a managed relational/vector store, swap for
  **pgvector**. Nothing above `store.py` changes.

## Limitations / future work

- **Extraction quality** drives claim-level healing. The offline `RuleBasedLLM`
  only catches `X is Y` / `X: Y` patterns and treats any non-identical value for
  the same `(subject, predicate)` as a contradiction; the Claude backend is far
  more robust. Entity/subject resolution is string-normalized, not coreference-
  aware ("the refund window" vs "return period" would be distinct subjects).
- **Effective dates** are parsed from front matter / file mtime / an override
  flag; richer in-document temporal extraction ("effective Q3 2024") is future
  work.
- **Conflict scope** is `(subject, predicate)`-keyed; cross-predicate or
  multi-hop contradictions (A implies not-B) aren't modeled.
- **Retrieval** ranks claims and chunks separately; a fused ranker and
  claim-grounded answer verification would tighten precision.

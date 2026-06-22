"""Temporal retrieval + answering.

Vector search runs over the set of chunks **valid at the query's ``as_of``**
(default: now / currently-valid). Superseded or invalidated content is filtered
out in SQL before ranking, so an answer never blends a stale version with the
current one — and ``as_of`` lets you deliberately time-travel to a past state.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from .embeddings import Embedder, default_embedder
from .llm import LLM, get_llm
from .store import SqliteStore


@dataclass
class Source:
    chunk_id: str
    text: str
    score: float
    document_key: str
    version_no: int
    valid_from: Optional[datetime]
    valid_to: Optional[datetime]


@dataclass
class RetrievalResult:
    question: str
    as_of: Optional[datetime]
    answer: str
    sources: list[Source]


def query(
    store: SqliteStore,
    question: str,
    *,
    as_of: Optional[datetime] = None,
    k: int = 5,
    embedder: Optional[Embedder] = None,
    llm: Optional[LLM] = None,
) -> RetrievalResult:
    embedder = embedder or default_embedder()
    llm = llm or get_llm()

    qemb = embedder.embed([question])[0]
    candidates = store.chunks_valid_at(as_of)
    ranked = store.vectors.search(qemb, candidates, k)

    # cache version -> document lookups for provenance
    doc_keys: dict[str, str] = {}
    ver_nos: dict[str, int] = {}
    for doc in store.all_documents():
        for v in store.versions_for(doc.id):
            doc_keys[v.id] = doc.key
            ver_nos[v.id] = v.version_no

    sources = [
        Source(
            chunk_id=c.id,
            text=c.text,
            score=score,
            document_key=doc_keys.get(c.version_id, "?"),
            version_no=ver_nos.get(c.version_id, 0),
            valid_from=c.valid_from,
            valid_to=c.valid_to,
        )
        for c, score in ranked
    ]

    answer = llm.answer(question, [s.text for s in sources], as_of)
    return RetrievalResult(question=question, as_of=as_of, answer=answer, sources=sources)

"""Logical-document identity and document-level superseding.

A new upload is matched to an existing logical document either by an explicit
``key`` (e.g. a filename stem or user-supplied id) or, failing that, by content
similarity to the centroid of an existing document's current chunks. When a
match is found, the prior version's chunks are closed off (``valid_to`` set to
the new version's effective date) and a ``supersedes`` edge is recorded.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np

from .models import Document, DocumentVersion
from .store import SqliteStore

DEFAULT_SIMILARITY_THRESHOLD = 0.6


def _centroid(embeddings: list[list[float]]) -> Optional[np.ndarray]:
    if not embeddings:
        return None
    mat = np.asarray(embeddings, dtype=np.float32)
    c = mat.mean(axis=0)
    n = np.linalg.norm(c)
    return c / n if n else c


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def match_document(
    store: SqliteStore,
    key: Optional[str],
    new_embeddings: list[list[float]],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> Optional[Document]:
    """Return the logical document this upload belongs to, or ``None`` if new."""
    if key:
        existing = store.find_document_by_key(key)
        if existing:
            return existing

    new_centroid = _centroid(new_embeddings)
    if new_centroid is None:
        return None

    best: Optional[Document] = None
    best_sim = threshold
    for doc in store.all_documents():
        latest = store.latest_version(doc.id)
        if not latest:
            continue
        cur = [c for c in store.current_chunks() if c.version_id == latest.id]
        doc_centroid = _centroid([c.embedding for c in cur])
        if doc_centroid is None:
            continue
        sim = _cosine(new_centroid, doc_centroid)
        if sim >= best_sim:
            best, best_sim = doc, sim
    return best


def supersede_previous(
    store: SqliteStore, document: Document, new_version: DocumentVersion
) -> Optional[DocumentVersion]:
    """Close off the prior version's chunks and link ``new_version`` to it.

    Returns the version that was superseded, or ``None`` if this is the first
    version of the document.
    """
    prior = [
        v
        for v in store.versions_for(document.id)
        if v.version_no < new_version.version_no
    ]
    if not prior:
        return None
    previous = max(prior, key=lambda v: v.version_no)

    store.supersede_version_chunks(
        previous.id, valid_to=new_version.effective_date, by_version_id=new_version.id
    )
    store.add_edge(
        relation="supersedes",
        src_type="version",
        src_id=new_version.id,
        dst_type="version",
        dst_id=previous.id,
        reason=f"v{new_version.version_no} supersedes v{previous.version_no}",
    )
    return previous

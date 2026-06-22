"""Ingestion pipeline.

parse → chunk → embed → match logical document → document-level supersede →
extract claims → resolve claim conflicts → commit.

Both self-healing mechanisms run on every ingest and are complementary:

* document-level superseding closes off the prior version's *prose chunks*;
* claim-level resolution invalidates only the *individual facts* that actually
  changed, leaving unchanged facts current even though their source text was
  replaced.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from .embeddings import Embedder, default_embedder
from .llm import LLM, get_llm
from .models import DocumentVersion
from .store import SqliteStore
from .versioning import match_document, supersede_previous

_FRONT_MATTER = re.compile(r"^(?P<k>[a-zA-Z_]+):\s*(?P<v>.+?)\s*$")
_VERSION_SUFFIX = re.compile(r"[ _\-]*v?\d+$", re.I)


@dataclass
class Conflict:
    subject: str
    predicate: str
    old_object: str
    new_object: str
    relation: str
    explanation: str


@dataclass
class IngestResult:
    document_key: str
    version_no: int
    chunks_added: int
    superseded_version_no: Optional[int]
    claims_added: int
    claims_invalidated: int
    conflicts: list[Conflict] = field(default_factory=list)


def derive_key(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return _VERSION_SUFFIX.sub("", stem).strip(" _-").lower() or stem.lower()


def parse_document(text: str) -> tuple[dict[str, str], list[str]]:
    """Split optional ``key: value`` front matter from the body, then chunk the
    body on blank lines."""
    lines = text.splitlines()
    meta: dict[str, str] = {}
    i = 0
    # leading contiguous front-matter block
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        m = _FRONT_MATTER.match(line)
        if m and m.group("k").lower() in {"key", "title", "effective_date", "date"}:
            meta[m.group("k").lower()] = m.group("v")
            i += 1
        else:
            break
    body = "\n".join(lines[i:])
    chunks = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    return meta, chunks


def _resolve_effective_date(
    meta: dict[str, str], override: Optional[datetime], path: str
) -> datetime:
    if override:
        return override
    raw = meta.get("effective_date") or meta.get("date")
    if raw:
        try:
            dt = datetime.fromisoformat(raw)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    try:
        return datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc)
    except OSError:
        return datetime.now(timezone.utc)


def ingest_text(
    store: SqliteStore,
    text: str,
    *,
    source_path: str,
    key: Optional[str] = None,
    effective_date: Optional[datetime] = None,
    embedder: Optional[Embedder] = None,
    llm: Optional[LLM] = None,
) -> IngestResult:
    embedder = embedder or default_embedder()
    llm = llm or get_llm()

    meta, chunk_texts = parse_document(text)
    key = key or meta.get("key") or derive_key(source_path)
    title = meta.get("title", key)
    eff = _resolve_effective_date(meta, effective_date, source_path)
    embeddings = embedder.embed(chunk_texts) if chunk_texts else []

    # ---- match logical document & create version ----------------------- #
    document = match_document(store, key, embeddings)
    if document is None:
        document = store.add_document(key=key, title=title)
    version = store.add_version(
        document_id=document.id, source_path=source_path, effective_date=eff, title=title
    )

    # ---- document-level supersede -------------------------------------- #
    previous = supersede_previous(store, document, version)

    # ---- store chunks --------------------------------------------------- #
    for ordinal, (ctext, emb) in enumerate(zip(chunk_texts, embeddings)):
        store.add_chunk(version, ordinal, ctext, emb)

    # ---- claim extraction + conflict resolution ------------------------ #
    claims_added = 0
    claims_invalidated = 0
    conflicts: list[Conflict] = []
    for ctext in chunk_texts:
        for extracted in llm.extract_claims(ctext):
            subj = extracted.subject.strip().lower()
            pred = extracted.predicate.strip().lower()
            existing = store.current_claims_for_subject(subj, pred)

            superseding = False
            duplicate = False
            for old in existing:
                if old.version_id == version.id:
                    continue  # same upload — don't fight itself
                verdict = llm.classify_conflict(extracted, old.object)
                if verdict.relation == "duplicate":
                    duplicate = True
                    continue
                if verdict.relation in {"contradicts", "refines"}:
                    superseding = True
                    conflicts.append(
                        Conflict(
                            subject=subj,
                            predicate=pred,
                            old_object=old.object,
                            new_object=extracted.object,
                            relation=verdict.relation,
                            explanation=verdict.explanation,
                        )
                    )

            if duplicate and not superseding:
                continue  # fact unchanged — keep the existing claim & its provenance

            new_claim = store.add_claim(version, subj, pred, extracted.object)
            claims_added += 1

            if superseding:
                for old in existing:
                    if old.version_id == version.id or old.valid_to is not None:
                        continue
                    store.invalidate_claim(old.id, valid_to=eff, by_claim_id=new_claim.id)
                    store.add_edge(
                        relation="invalidates",
                        src_type="claim",
                        src_id=new_claim.id,
                        dst_type="claim",
                        dst_id=old.id,
                        reason=f"{subj}/{pred}: '{old.object}' -> '{extracted.object}'",
                    )
                    claims_invalidated += 1

    return IngestResult(
        document_key=key,
        version_no=version.version_no,
        chunks_added=len(chunk_texts),
        superseded_version_no=previous.version_no if previous else None,
        claims_added=claims_added,
        claims_invalidated=claims_invalidated,
        conflicts=conflicts,
    )


def ingest_file(store: SqliteStore, path: str, **kwargs) -> IngestResult:
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    return ingest_text(store, text, source_path=path, **kwargs)

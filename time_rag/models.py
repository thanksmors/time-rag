"""Core data model for time-aware, self-healing RAG.

Everything that the system stores carries **bitemporal** metadata so we can
answer two different questions:

* *transaction time* (``transaction_time``) — when did we learn/ingest this?
* *valid time* (``valid_from`` / ``valid_to``) — when is the fact true in the
  world? ``valid_to is None`` means "still current". Superseding a record sets
  its ``valid_to`` to the moment the newer record takes effect.

The dataclasses here are the persisted records (see ``store.py``). The Pydantic
models are the structured-output schemas the LLM populates (see ``claims.py``).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field


def new_id(prefix: str) -> str:
    """A short, readable, unique id (e.g. ``chunk_3f9a...``)."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------- #
# Persisted records
# --------------------------------------------------------------------------- #


@dataclass
class Document:
    """A *logical* document — the thing that has versions.

    ``key`` is the stable identity used to group uploads (e.g. ``"refund-policy"``).
    Two uploads with the same key, or that match by content similarity, become
    successive versions of the same ``Document``.
    """

    id: str
    key: str
    title: str
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class DocumentVersion:
    """One concrete upload of a logical document."""

    id: str
    document_id: str
    version_no: int
    source_path: str
    ingested_at: datetime  # transaction time
    effective_date: datetime  # valid_from for everything in this version
    title: str = ""


@dataclass
class Chunk:
    """A retrievable text span with its embedding and validity interval."""

    id: str
    version_id: str
    document_id: str
    ordinal: int
    text: str
    embedding: list[float]
    transaction_time: datetime
    valid_from: datetime
    valid_to: Optional[datetime] = None  # None => currently valid
    superseded_by_version_id: Optional[str] = None

    @property
    def is_current(self) -> bool:
        return self.valid_to is None


@dataclass
class Claim:
    """A structured fact extracted from a document version.

    A claim is the unit at which *fact-level* self-healing happens: when a newer
    claim contradicts an older one about the same ``(subject, predicate)``, the
    older claim's ``valid_to`` is closed off and ``invalidated_by_claim_id`` is
    set, while the surrounding prose chunks may remain valid.
    """

    id: str
    version_id: str
    document_id: str
    subject: str
    predicate: str
    object: str
    transaction_time: datetime
    valid_from: datetime
    valid_to: Optional[datetime] = None
    invalidated_by_claim_id: Optional[str] = None

    @property
    def is_current(self) -> bool:
        return self.valid_to is None


@dataclass
class Edge:
    """A provenance/graph edge (supersedes, invalidates, ...).

    Kept generic so the same table records document-version supersede chains and
    claim invalidation links. Traversed with recursive CTEs in the store.
    """

    id: str
    relation: str  # 'supersedes' | 'invalidates'
    src_type: str  # 'version' | 'claim'
    src_id: str
    dst_type: str
    dst_id: str
    reason: str = ""
    created_at: datetime = field(default_factory=utcnow)


# --------------------------------------------------------------------------- #
# LLM structured-output schemas
# --------------------------------------------------------------------------- #


class ExtractedClaim(BaseModel):
    """One fact the extractor pulled out of a chunk."""

    subject: str = Field(description="The entity the fact is about, normalized.")
    predicate: str = Field(description="The attribute/relation, normalized (snake_case).")
    object: str = Field(description="The value of the attribute, as stated.")


class ClaimList(BaseModel):
    claims: list[ExtractedClaim] = Field(default_factory=list)


class ConflictVerdict(BaseModel):
    """How a new claim relates to an existing claim about the same subject."""

    relation: str = Field(
        description="One of: 'contradicts', 'refines', 'independent', 'duplicate'."
    )
    explanation: str = Field(default="", description="One sentence of justification.")

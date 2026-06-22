"""Storage layer: SQLite for the relational/temporal/graph layer, plus a
pluggable vector index for similarity search.

The plan calls for Chroma as the vector backend. ``chromadb`` could not be
installed in the build sandbox (a system PyYAML conflict), and a separate vector
store also introduces a consistency seam with the temporal metadata. So the
default and canonical path here keeps embeddings in SQLite and ranks them with a
NumPy cosine pass (:class:`NumpyVectorIndex`) — fully offline and always exactly
consistent with the validity filter. A :class:`ChromaVectorIndex` adapter is
provided and auto-selected when ``chromadb`` is importable; the :class:`Store`
ABC is the seam for swapping in Neo4j/pgvector later.
"""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional

import numpy as np

from .models import (
    Chunk,
    Claim,
    Document,
    DocumentVersion,
    Edge,
    new_id,
    utcnow,
)


def _dt(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _parse_dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    key TEXT UNIQUE,
    title TEXT,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS versions (
    id TEXT PRIMARY KEY,
    document_id TEXT,
    version_no INTEGER,
    source_path TEXT,
    ingested_at TEXT,
    effective_date TEXT,
    title TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    version_id TEXT,
    document_id TEXT,
    ordinal INTEGER,
    text TEXT,
    embedding TEXT,
    transaction_time TEXT,
    valid_from TEXT,
    valid_to TEXT,
    superseded_by_version_id TEXT
);
CREATE TABLE IF NOT EXISTS claims (
    id TEXT PRIMARY KEY,
    version_id TEXT,
    document_id TEXT,
    subject TEXT,
    predicate TEXT,
    object TEXT,
    transaction_time TEXT,
    valid_from TEXT,
    valid_to TEXT,
    invalidated_by_claim_id TEXT
);
CREATE TABLE IF NOT EXISTS edges (
    id TEXT PRIMARY KEY,
    relation TEXT,
    src_type TEXT,
    src_id TEXT,
    dst_type TEXT,
    dst_id TEXT,
    reason TEXT,
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_claims_subject ON claims(subject, predicate);
"""


class Store(ABC):
    """Backend seam. A Neo4j/pgvector implementation would subclass this."""

    @abstractmethod
    def find_document_by_key(self, key: str) -> Optional[Document]: ...

    @abstractmethod
    def latest_version(self, document_id: str) -> Optional[DocumentVersion]: ...


class SqliteStore(Store):
    def __init__(self, path: str = "time_rag.db") -> None:
        self._db = sqlite3.connect(path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        self._db.commit()
        self.vectors: VectorIndex = make_vector_index(self)

    def close(self) -> None:
        self._db.close()

    # ---- documents & versions ------------------------------------------- #

    def add_document(self, key: str, title: str) -> Document:
        doc = Document(id=new_id("doc"), key=key, title=title)
        self._db.execute(
            "INSERT INTO documents(id, key, title, created_at) VALUES (?,?,?,?)",
            (doc.id, doc.key, doc.title, _dt(doc.created_at)),
        )
        self._db.commit()
        return doc

    def find_document_by_key(self, key: str) -> Optional[Document]:
        row = self._db.execute("SELECT * FROM documents WHERE key=?", (key,)).fetchone()
        return self._doc(row) if row else None

    def all_documents(self) -> list[Document]:
        rows = self._db.execute("SELECT * FROM documents ORDER BY created_at").fetchall()
        return [self._doc(r) for r in rows]

    def add_version(
        self,
        document_id: str,
        source_path: str,
        effective_date: datetime,
        title: str = "",
    ) -> DocumentVersion:
        n = self._db.execute(
            "SELECT COALESCE(MAX(version_no), 0) + 1 AS n FROM versions WHERE document_id=?",
            (document_id,),
        ).fetchone()["n"]
        ver = DocumentVersion(
            id=new_id("ver"),
            document_id=document_id,
            version_no=n,
            source_path=source_path,
            ingested_at=utcnow(),
            effective_date=effective_date,
            title=title,
        )
        self._db.execute(
            "INSERT INTO versions(id, document_id, version_no, source_path, ingested_at, "
            "effective_date, title) VALUES (?,?,?,?,?,?,?)",
            (
                ver.id,
                ver.document_id,
                ver.version_no,
                ver.source_path,
                _dt(ver.ingested_at),
                _dt(ver.effective_date),
                ver.title,
            ),
        )
        self._db.commit()
        return ver

    def latest_version(self, document_id: str) -> Optional[DocumentVersion]:
        row = self._db.execute(
            "SELECT * FROM versions WHERE document_id=? ORDER BY version_no DESC LIMIT 1",
            (document_id,),
        ).fetchone()
        return self._ver(row) if row else None

    def versions_for(self, document_id: str) -> list[DocumentVersion]:
        rows = self._db.execute(
            "SELECT * FROM versions WHERE document_id=? ORDER BY version_no", (document_id,)
        ).fetchall()
        return [self._ver(r) for r in rows]

    # ---- chunks ---------------------------------------------------------- #

    def add_chunk(
        self,
        version: DocumentVersion,
        ordinal: int,
        text: str,
        embedding: list[float],
    ) -> Chunk:
        chunk = Chunk(
            id=new_id("chunk"),
            version_id=version.id,
            document_id=version.document_id,
            ordinal=ordinal,
            text=text,
            embedding=embedding,
            transaction_time=version.ingested_at,
            valid_from=version.effective_date,
        )
        self._db.execute(
            "INSERT INTO chunks(id, version_id, document_id, ordinal, text, embedding, "
            "transaction_time, valid_from, valid_to, superseded_by_version_id) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                chunk.id,
                chunk.version_id,
                chunk.document_id,
                chunk.ordinal,
                chunk.text,
                json.dumps(embedding),
                _dt(chunk.transaction_time),
                _dt(chunk.valid_from),
                None,
                None,
            ),
        )
        self._db.commit()
        self.vectors.add(chunk)
        return chunk

    def supersede_version_chunks(
        self, old_version_id: str, valid_to: datetime, by_version_id: str
    ) -> int:
        cur = self._db.execute(
            "UPDATE chunks SET valid_to=?, superseded_by_version_id=? "
            "WHERE version_id=? AND valid_to IS NULL",
            (_dt(valid_to), by_version_id, old_version_id),
        )
        self._db.commit()
        return cur.rowcount

    def current_chunks(self) -> list[Chunk]:
        rows = self._db.execute("SELECT * FROM chunks WHERE valid_to IS NULL").fetchall()
        return [self._chunk(r) for r in rows]

    def chunks_valid_at(self, as_of: Optional[datetime]) -> list[Chunk]:
        if as_of is None:
            return self.current_chunks()
        iso = as_of.isoformat()
        rows = self._db.execute(
            "SELECT * FROM chunks WHERE valid_from <= ? "
            "AND (valid_to IS NULL OR valid_to > ?)",
            (iso, iso),
        ).fetchall()
        return [self._chunk(r) for r in rows]

    # ---- claims ---------------------------------------------------------- #

    def add_claim(
        self,
        version: DocumentVersion,
        subject: str,
        predicate: str,
        obj: str,
    ) -> Claim:
        claim = Claim(
            id=new_id("claim"),
            version_id=version.id,
            document_id=version.document_id,
            subject=subject,
            predicate=predicate,
            object=obj,
            transaction_time=version.ingested_at,
            valid_from=version.effective_date,
        )
        self._db.execute(
            "INSERT INTO claims(id, version_id, document_id, subject, predicate, object, "
            "transaction_time, valid_from, valid_to, invalidated_by_claim_id) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                claim.id,
                claim.version_id,
                claim.document_id,
                claim.subject,
                claim.predicate,
                claim.object,
                _dt(claim.transaction_time),
                _dt(claim.valid_from),
                None,
                None,
            ),
        )
        self._db.commit()
        return claim

    def current_claims_for_subject(self, subject: str, predicate: str) -> list[Claim]:
        rows = self._db.execute(
            "SELECT * FROM claims WHERE subject=? AND predicate=? AND valid_to IS NULL",
            (subject, predicate),
        ).fetchall()
        return [self._claim(r) for r in rows]

    def invalidate_claim(
        self, claim_id: str, valid_to: datetime, by_claim_id: str
    ) -> None:
        self._db.execute(
            "UPDATE claims SET valid_to=?, invalidated_by_claim_id=? WHERE id=?",
            (_dt(valid_to), by_claim_id, claim_id),
        )
        self._db.commit()

    def claims_valid_at(self, as_of: Optional[datetime]) -> list[Claim]:
        if as_of is None:
            rows = self._db.execute("SELECT * FROM claims WHERE valid_to IS NULL").fetchall()
        else:
            iso = as_of.isoformat()
            rows = self._db.execute(
                "SELECT * FROM claims WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)",
                (iso, iso),
            ).fetchall()
        return [self._claim(r) for r in rows]

    # ---- edges & history ------------------------------------------------- #

    def add_edge(
        self,
        relation: str,
        src_type: str,
        src_id: str,
        dst_type: str,
        dst_id: str,
        reason: str = "",
    ) -> Edge:
        edge = Edge(
            id=new_id("edge"),
            relation=relation,
            src_type=src_type,
            src_id=src_id,
            dst_type=dst_type,
            dst_id=dst_id,
            reason=reason,
        )
        self._db.execute(
            "INSERT INTO edges(id, relation, src_type, src_id, dst_type, dst_id, reason, "
            "created_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                edge.id,
                edge.relation,
                edge.src_type,
                edge.src_id,
                edge.dst_type,
                edge.dst_id,
                edge.reason,
                _dt(edge.created_at),
            ),
        )
        self._db.commit()
        return edge

    def supersede_chain(self, version_id: str) -> list[str]:
        """Walk the supersedes edges backwards from ``version_id`` via a recursive CTE."""
        rows = self._db.execute(
            """
            WITH RECURSIVE chain(vid) AS (
                SELECT ?
                UNION ALL
                SELECT e.dst_id FROM edges e
                JOIN chain c ON e.src_id = c.vid
                WHERE e.relation = 'supersedes' AND e.src_type = 'version'
            )
            SELECT vid FROM chain
            """,
            (version_id,),
        ).fetchall()
        return [r["vid"] for r in rows]

    def edges_into_version(self, version_id: str) -> list[Edge]:
        rows = self._db.execute(
            "SELECT * FROM edges WHERE relation='supersedes' AND dst_id=?", (version_id,)
        ).fetchall()
        return [self._edge(r) for r in rows]

    # ---- row mappers ----------------------------------------------------- #

    @staticmethod
    def _doc(r: sqlite3.Row) -> Document:
        return Document(id=r["id"], key=r["key"], title=r["title"], created_at=_parse_dt(r["created_at"]))

    @staticmethod
    def _ver(r: sqlite3.Row) -> DocumentVersion:
        return DocumentVersion(
            id=r["id"],
            document_id=r["document_id"],
            version_no=r["version_no"],
            source_path=r["source_path"],
            ingested_at=_parse_dt(r["ingested_at"]),
            effective_date=_parse_dt(r["effective_date"]),
            title=r["title"] or "",
        )

    @staticmethod
    def _chunk(r: sqlite3.Row) -> Chunk:
        return Chunk(
            id=r["id"],
            version_id=r["version_id"],
            document_id=r["document_id"],
            ordinal=r["ordinal"],
            text=r["text"],
            embedding=json.loads(r["embedding"]),
            transaction_time=_parse_dt(r["transaction_time"]),
            valid_from=_parse_dt(r["valid_from"]),
            valid_to=_parse_dt(r["valid_to"]),
            superseded_by_version_id=r["superseded_by_version_id"],
        )

    @staticmethod
    def _claim(r: sqlite3.Row) -> Claim:
        return Claim(
            id=r["id"],
            version_id=r["version_id"],
            document_id=r["document_id"],
            subject=r["subject"],
            predicate=r["predicate"],
            object=r["object"],
            transaction_time=_parse_dt(r["transaction_time"]),
            valid_from=_parse_dt(r["valid_from"]),
            valid_to=_parse_dt(r["valid_to"]),
            invalidated_by_claim_id=r["invalidated_by_claim_id"],
        )

    @staticmethod
    def _edge(r: sqlite3.Row) -> Edge:
        return Edge(
            id=r["id"],
            relation=r["relation"],
            src_type=r["src_type"],
            src_id=r["src_id"],
            dst_type=r["dst_type"],
            dst_id=r["dst_id"],
            reason=r["reason"] or "",
            created_at=_parse_dt(r["created_at"]),
        )


# --------------------------------------------------------------------------- #
# Vector index
# --------------------------------------------------------------------------- #


class VectorIndex(ABC):
    @abstractmethod
    def add(self, chunk: Chunk) -> None: ...

    @abstractmethod
    def search(
        self, query_embedding: list[float], candidates: list[Chunk], k: int
    ) -> list[tuple[Chunk, float]]: ...


class NumpyVectorIndex(VectorIndex):
    """Exact cosine ranking over a caller-supplied candidate set.

    The candidate set is already filtered by temporal validity in SQL, so this
    never has to reconcile a stale ANN index with the validity filter — ranking
    and filtering are always consistent.
    """

    def add(self, chunk: Chunk) -> None:  # vectors live in SQLite; nothing to do
        return None

    def search(
        self, query_embedding: list[float], candidates: list[Chunk], k: int
    ) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        q = np.asarray(query_embedding, dtype=np.float32)
        qn = np.linalg.norm(q) or 1.0
        mat = np.asarray([c.embedding for c in candidates], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1)
        norms[norms == 0] = 1.0
        sims = (mat @ q) / (norms * qn)
        order = np.argsort(-sims)[:k]
        return [(candidates[i], float(sims[i])) for i in order]


def make_vector_index(store: "SqliteStore") -> VectorIndex:
    """Return a Chroma-backed index if available, else the NumPy default."""
    try:  # pragma: no cover - exercised only when chromadb is installed
        import chromadb  # noqa: F401

        return ChromaVectorIndex(store)
    except Exception:
        return NumpyVectorIndex()


class ChromaVectorIndex(VectorIndex):  # pragma: no cover - optional backend
    """Adapter used automatically when ``chromadb`` is importable.

    Queries Chroma for nearest neighbours, then intersects with the
    validity-filtered candidate set so retrieval stays temporally correct.
    """

    def __init__(self, store: "SqliteStore") -> None:
        import chromadb

        self._client = chromadb.Client()
        self._coll = self._client.get_or_create_collection("time_rag_chunks")

    def add(self, chunk: Chunk) -> None:
        self._coll.add(ids=[chunk.id], embeddings=[chunk.embedding], documents=[chunk.text])

    def search(
        self, query_embedding: list[float], candidates: list[Chunk], k: int
    ) -> list[tuple[Chunk, float]]:
        by_id = {c.id: c for c in candidates}
        if not by_id:
            return []
        res = self._coll.query(
            query_embeddings=[query_embedding],
            n_results=min(len(by_id) * 4 + k, max(self._coll.count(), 1)),
        )
        out: list[tuple[Chunk, float]] = []
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for cid, dist in zip(ids, dists):
            if cid in by_id:
                out.append((by_id[cid], 1.0 - float(dist)))
            if len(out) >= k:
                break
        return out

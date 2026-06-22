"""time_rag — a time-aware, self-healing RAG knowledge base."""

from .ingest import IngestResult, ingest_file, ingest_text
from .retrieve import RetrievalResult, query
from .store import SqliteStore

__all__ = [
    "SqliteStore",
    "ingest_file",
    "ingest_text",
    "IngestResult",
    "query",
    "RetrievalResult",
]

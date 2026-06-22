#!/usr/bin/env python3
"""Command-line interface for the time-aware, self-healing RAG MVP.

    python cli.py ingest examples/refund-policy_v1.md
    python cli.py ingest examples/refund-policy_v2.md
    python cli.py query "what is the current refund policy?"
    python cli.py query "what was the policy?" --as-of 2024-01-15
    python cli.py history refund-policy
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

from time_rag.ingest import ingest_file
from time_rag.retrieve import query
from time_rag.store import SqliteStore


def _parse_date(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def cmd_ingest(store: SqliteStore, args: argparse.Namespace) -> None:
    eff = _parse_date(args.effective_date) if args.effective_date else None
    res = ingest_file(store, args.path, key=args.key, effective_date=eff)
    print(f"Ingested '{args.path}' as document '{res.document_key}' v{res.version_no}")
    print(f"  chunks added: {res.chunks_added}")
    if res.superseded_version_no is not None:
        print(f"  superseded prior version: v{res.superseded_version_no}")
    print(f"  claims added: {res.claims_added}, invalidated: {res.claims_invalidated}")
    for c in res.conflicts:
        print(f"  ⚠ {c.subject}/{c.predicate}: '{c.old_object}' → '{c.new_object}' [{c.relation}]")


def cmd_query(store: SqliteStore, args: argparse.Namespace) -> None:
    as_of = _parse_date(args.as_of) if args.as_of else None
    res = query(store, args.question, as_of=as_of, k=args.k)
    label = f"as of {as_of.date()}" if as_of else "current"
    print(f"Q ({label}): {res.question}\n")
    print(res.answer)
    print("\nSources:")
    for s in res.sources:
        window = f"{s.valid_from.date() if s.valid_from else '?'}–" + (
            s.valid_to.date().isoformat() if s.valid_to else "now"
        )
        print(f"  [{s.document_key} v{s.version_no} | valid {window} | score {s.score:.3f}]")
        print(f"    {s.text[:120]}")


def cmd_history(store: SqliteStore, args: argparse.Namespace) -> None:
    doc = store.find_document_by_key(args.key)
    if not doc:
        print(f"No document with key '{args.key}'")
        return
    print(f"Document '{doc.key}' ({doc.title})")
    for v in store.versions_for(doc.id):
        cur = [c for c in store.current_chunks() if c.version_id == v.id]
        superseded_by = store.edges_into_version(v.id)
        flag = ""
        if superseded_by:
            srcs = ", ".join(e.src_id for e in superseded_by)
            flag = f"  (superseded by {srcs})"
        print(
            f"  v{v.version_no}  effective {v.effective_date.date()}  "
            f"ingested {v.ingested_at.date()}  current_chunks={len(cur)}{flag}"
        )
    print("  Current claims:")
    for c in store.claims_valid_at(None):
        if c.document_id == doc.id:
            print(f"    • {c.subject} / {c.predicate} = {c.object}")


def main() -> None:
    p = argparse.ArgumentParser(description="Time-aware, self-healing RAG")
    p.add_argument("--db", default="time_rag.db", help="SQLite database path")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="Ingest a document")
    pi.add_argument("path")
    pi.add_argument("--key", help="Logical document key (else derived from filename)")
    pi.add_argument("--effective-date", help="When this version's facts take effect (ISO)")

    pq = sub.add_parser("query", help="Ask a question")
    pq.add_argument("question")
    pq.add_argument("--as-of", help="Answer as the KB stood on this ISO date")
    pq.add_argument("-k", type=int, default=5, help="Number of passages to retrieve")

    ph = sub.add_parser("history", help="Show a document's version & claim history")
    ph.add_argument("key")

    args = p.parse_args()
    store = SqliteStore(args.db)
    try:
        {"ingest": cmd_ingest, "query": cmd_query, "history": cmd_history}[args.cmd](store, args)
    finally:
        store.close()


if __name__ == "__main__":
    main()

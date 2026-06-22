"""Shared fixtures: deterministic, offline ingest of a two-version policy doc."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from time_rag.embeddings import HashingEmbedder
from time_rag.ingest import ingest_text
from time_rag.llm import RuleBasedLLM
from time_rag.store import SqliteStore

V1 = """key: refund-policy
title: Refund Policy

Refund window is 30 days from the date of delivery.

Refund method is the original payment method.

Shipping fee is non-refundable.
"""

V2 = """key: refund-policy
title: Refund Policy

Refund window is 14 days from the date of delivery.

Refund method is the original payment method.

Shipping fee is non-refundable.
"""

JAN_2024 = datetime(2024, 1, 1, tzinfo=timezone.utc)
JUN_2024 = datetime(2024, 6, 1, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path):
    s = SqliteStore(str(tmp_path / "test.db"))
    yield s
    s.close()


@pytest.fixture
def offline():
    return {"embedder": HashingEmbedder(), "llm": RuleBasedLLM()}


@pytest.fixture
def two_versions(store, offline):
    """Ingest v1 (Jan) then v2 (Jun) and return the store plus both results."""
    r1 = ingest_text(
        store, V1, source_path="refund-policy_v1.md", effective_date=JAN_2024, **offline
    )
    r2 = ingest_text(
        store, V2, source_path="refund-policy_v2.md", effective_date=JUN_2024, **offline
    )
    return store, r1, r2

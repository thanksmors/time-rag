"""Temporal retrieval: default = current, --as-of = time travel."""

from __future__ import annotations

from datetime import datetime, timezone

from time_rag.retrieve import query

MAR_2024 = datetime(2024, 3, 1, tzinfo=timezone.utc)


def test_current_query_returns_only_v2(two_versions, offline):
    store, _, _ = two_versions
    res = query(store, "how long is the refund window?", **offline)
    assert res.sources, "expected at least one retrieved source"
    # nothing from the superseded v1 should surface
    assert all(s.version_no == 2 for s in res.sources)
    assert all(s.valid_to is None for s in res.sources)
    # the current value is retrievable; the stale value never leaks
    texts = " ".join(s.text for s in res.sources)
    assert "14 days" in texts
    assert "30 days" not in texts


def test_as_of_query_time_travels_to_v1(two_versions, offline):
    store, _, _ = two_versions
    res = query(store, "how long is the refund window?", as_of=MAR_2024, **offline)
    assert res.sources
    assert all(s.version_no == 1 for s in res.sources)
    # time-travel surfaces the value that was valid then, not the current one
    texts = " ".join(s.text for s in res.sources)
    assert "30 days" in texts
    assert "14 days" not in texts


def test_as_of_before_anything_returns_nothing(two_versions, offline):
    store, _, _ = two_versions
    res = query(
        store,
        "refund window?",
        as_of=datetime(2023, 1, 1, tzinfo=timezone.utc),
        **offline,
    )
    assert res.sources == []

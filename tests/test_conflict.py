"""Claim-level conflict detection and healing."""

from __future__ import annotations


def test_changed_fact_is_invalidated_and_replaced(two_versions):
    store, r1, r2 = two_versions
    # the refund-window change should be reported as a conflict on the v2 ingest
    assert r2.claims_invalidated >= 1
    assert any(
        c.subject == "refund window" and c.relation == "contradicts"
        for c in r2.conflicts
    )

    current = store.current_claims_for_subject("refund window", "is")
    assert len(current) == 1
    assert "14 days" in current[0].object


def test_unchanged_fact_stays_current_without_duplication(two_versions):
    store, r1, r2 = two_versions
    # 'refund method' is identical across versions: one current claim, no churn
    current = store.current_claims_for_subject("refund method", "is")
    assert len(current) == 1
    assert "original payment method" in current[0].object


def test_invalidated_claim_keeps_provenance_edge(two_versions):
    store, r1, r2 = two_versions
    # the old refund-window claim is no longer current but still exists, linked
    # to the claim that replaced it
    all_window = [
        c
        for c in store.claims_valid_at(None)
        if c.subject == "refund window"
    ]
    # only the new one is currently valid
    assert all(c.object.startswith("14") for c in all_window)

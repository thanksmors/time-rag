"""Document-level versioning and superseding."""

from __future__ import annotations


def test_second_upload_becomes_v2_of_same_document(two_versions):
    store, r1, r2 = two_versions
    assert r1.version_no == 1
    assert r2.version_no == 2
    assert r2.superseded_version_no == 1
    # both uploads collapsed into one logical document
    assert len(store.all_documents()) == 1


def test_v1_chunks_are_closed_off_and_v2_chunks_current(two_versions):
    store, r1, r2 = two_versions
    doc = store.find_document_by_key("refund-policy")
    versions = store.versions_for(doc.id)
    v1, v2 = versions[0], versions[1]

    current = store.current_chunks()
    current_versions = {c.version_id for c in current}
    assert v2.id in current_versions
    assert v1.id not in current_versions  # every v1 chunk was superseded


def test_supersede_edge_recorded(two_versions):
    store, r1, r2 = two_versions
    doc = store.find_document_by_key("refund-policy")
    v1, v2 = store.versions_for(doc.id)

    edges = store.edges_into_version(v1.id)
    assert len(edges) == 1
    assert edges[0].relation == "supersedes"
    assert edges[0].src_id == v2.id

    # recursive-CTE walk of the supersede chain from the newest version
    chain = store.supersede_chain(v2.id)
    assert v1.id in chain and v2.id in chain

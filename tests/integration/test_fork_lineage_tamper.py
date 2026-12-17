"""Multi-level fork ancestry (parent -> child -> grandchild): verification and tampering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import merkletape as mt
from helpers import edit_event, edit_manifest, requires_crypto, rfc_key
from merkletape import Intervention
from merkletape.core.manifest import sign_manifest
from merkletape.core.store.bundle import DirBundle, open_bundle
from merkletape.core.verify import InvalidReason, lineage_events, verify_run_full
from refund_agents import World, make_agent

pytestmark = requires_crypto


def _three_levels(tmp_path: Path) -> tuple[Path, list[str], Any]:
    key = rfc_key()
    world = World()
    path = tmp_path / "run.mtape"
    root = mt.run(path, make_agent(world), {"request": "refund C-1"}, signing_key=key).run_id
    seqs = [e["seq"] for e in lineage_events(open_bundle(path), root)
            if e["event_type"] == "TOOL_RESULT"]
    child = mt.fork(path, make_agent(world), at=seqs[0], run_id=root, signing_key=key,
                    intervention=Intervention("tool_result",
                                              (("/payload/result/tier", "gold"),)))
    # The grandchild forks the child inside the child's own events (its issue_refund result).
    gseq = next(e["seq"] for e in child.events if e["event_type"] == "TOOL_RESULT"
                and e["actor"]["name"] == "issue_refund")
    grand = mt.fork(path, make_agent(world), at=gseq, run_id=child.run_id, signing_key=key,
                    intervention=Intervention("tool_result",
                                              (("/payload/result/refund_id", "rf_9"),)))
    return path, [root, child.run_id, grand.run_id], key


def test_grandchild_verifies_through_every_ancestor(tmp_path: Path) -> None:
    path, (root, child, grand), key = _three_levels(tmp_path)
    bundle = open_bundle(path)
    res = verify_run_full(bundle, grand, require_signed=True, expected_key_id=key.key_id)
    assert res.result.ok, res.result.summary()
    assert [a["run_id"] for a in res.manifest["ancestors"]] == [child, root]
    lineage = lineage_events(bundle, grand)
    assert [e["seq"] for e in lineage] == list(range(len(lineage)))
    assert {e["run_id"] for e in lineage} == {root, child, grand}
    rp = mt.replay(path, make_agent(World()), run_id=grand)
    assert rp.matched


def test_tampered_root_event_invalidates_the_grandchild(tmp_path: Path) -> None:
    path, (root, child, grand), _ = _three_levels(tmp_path)
    bundle = DirBundle(path)
    edit_event(bundle, 2, lambda ev: ev["payload"].update(model="tampered"), root)
    for rid in (child, grand):
        res = verify_run_full(bundle, rid).result
        assert res.reason is InvalidReason.ANCESTOR_INVALID


def test_rewritten_child_manifest_breaks_the_grandchild(tmp_path: Path) -> None:
    path, (root, child, grand), key = _three_levels(tmp_path)
    # Re-signing a modified child manifest changes its digest, which the grandchild committed.
    def resign(m: dict[str, Any]) -> None:
        new = sign_manifest({**m, "normalizers": {}}, key)
        m.clear()
        m.update(new)

    edit_manifest(DirBundle(path), resign, child)
    bundle = open_bundle(path)
    assert verify_run_full(bundle, child).result.ok
    assert verify_run_full(bundle, grand).result.reason is InvalidReason.ANCESTRY_MISMATCH


def test_grandchild_manifest_with_forged_ancestry(tmp_path: Path) -> None:
    path, (root, child, grand), key = _three_levels(tmp_path)

    def forge(m: dict[str, Any]) -> None:
        new = sign_manifest({**m, "ancestors": m["ancestors"][:1]}, key)
        m.clear()
        m.update(new)

    edit_manifest(DirBundle(path), forge, grand)
    res = verify_run_full(open_bundle(path), grand).result
    assert res.reason is InvalidReason.ANCESTRY_MISMATCH


def test_fork_origin_pointing_at_a_different_event(tmp_path: Path) -> None:
    path, (root, child, grand), key = _three_levels(tmp_path)
    edit_event(DirBundle(path), 0,
               lambda ev: ev["fork_origin"].update(source_event_hash="sha256:" + "0" * 64),
               grand)
    res = verify_run_full(open_bundle(path), grand).result
    assert not res.ok
    assert res.reason in (InvalidReason.EVENT_HASH_MISMATCH, InvalidReason.FORK_ORIGIN_INVALID,
                          InvalidReason.PARENT_LINK_BROKEN)


def test_missing_middle_run(tmp_path: Path) -> None:
    path, (root, child, grand), _ = _three_levels(tmp_path)
    (path / "runs" / child / "events.jsonl").unlink()
    res = verify_run_full(open_bundle(path), grand).result
    assert res.reason is InvalidReason.ANCESTOR_INVALID
    with pytest.raises(ValueError):
        lineage_events(open_bundle(path), grand)

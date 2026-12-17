"""LIVE_SHADOW: live external-state changes are detected as STALE_EXTERNAL_STATE (B10)."""

from __future__ import annotations

from pathlib import Path

import merkletape as mt
from helpers import requires_crypto, rfc_key
from merkletape import GuardPolicy, StalePolicy
from merkletape.core.store.bundle import open_bundle
from refund_agents import World, make_agent

TASK = {"request": "refund C-1"}


def test_unchanged_world_matches(tmp_path: Path) -> None:
    world = World()
    path = tmp_path / "r.mtape"
    rid = mt.run(path, make_agent(world), TASK).run_id
    world.executor_calls.clear()
    sh = mt.shadow(path, make_agent(world), run_id=rid)
    assert sh.matched, sh.certificate.data["divergence"]
    assert sh.certificate.data["replay"]["mode"] == "LIVE_SHADOW"
    assert sh.guard["stale_state_flags"] == 0
    assert world.executor_calls["get_customer"] == 1  # READ_ONLY runs live in LIVE_SHADOW
    assert world.executor_calls["issue_refund"] == 0  # IRREVERSIBLE is virtualized
    assert mt.verify_certificate(sh.certificate.data, open_bundle(path)).ok


def test_external_state_change_is_stale_external_state(tmp_path: Path) -> None:
    world = World()
    path = tmp_path / "r.mtape"
    rid = mt.run(path, make_agent(world), TASK).run_id
    world.crm_version += 1  # someone else updated the CRM record after recording
    world.executor_calls.clear()
    sh = mt.shadow(path, make_agent(world), run_id=rid)
    cert = sh.certificate.data
    assert cert["verdict"] == "DIVERGED"
    assert cert["divergence"]["divergence_reason"] == "STALE_EXTERNAL_STATE"
    assert cert["guard"]["stale_state_flags"] == 1
    snaps = [e for e in sh.events if e["event_type"] == "STATE_SNAPSHOT"]
    assert snaps[0]["payload"]["check"]["verdict"] == "STALE_STATE"
    assert world.executor_calls["issue_refund"] == 0
    check = mt.verify_certificate(cert, open_bundle(path))
    assert check.ok, check.summary()


def test_stale_policy_fail_aborts_the_shadow_run(tmp_path: Path) -> None:
    world = World()
    path = tmp_path / "r.mtape"
    rid = mt.run(path, make_agent(world), TASK).run_id
    world.crm_version += 1
    sh = mt.shadow(path, make_agent(world), run_id=rid,
                   policy=GuardPolicy(stale_policy=StalePolicy.FAIL))
    assert sh.status == "aborted"
    assert sh.certificate.data["verdict"] == "DIVERGED"
    assert sh.certificate.data["divergence"]["divergence_reason"] == "STALE_EXTERNAL_STATE"


@requires_crypto
def test_signed_shadow_certificate(tmp_path: Path) -> None:
    key = rfc_key()
    world = World()
    path = tmp_path / "r.mtape"
    rid = mt.run(path, make_agent(world), TASK, signing_key=key).run_id
    world.crm_version += 1
    sh = mt.shadow(path, make_agent(world), run_id=rid, signing_key=key)
    check = mt.verify_certificate(sh.certificate.data, open_bundle(path),
                                  expected_verifier_key_id=key.key_id)
    assert check.ok and check.signed
    assert mt.verify_run(open_bundle(path), sh.shadow_run_id, require_signed=True).ok

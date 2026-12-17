"""HYBRID_FORK: prefix replay, interventions, fork_origin, guard behaviour after the fork."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import merkletape as mt
from guard_agents import SWorld, make_schedule_agent
from helpers import requires_crypto, rfc_key
from merkletape import ForkError, GuardPolicy, Intervention, StalePolicy
from merkletape.core.events import EventType
from merkletape.core.hashing import intervention_digest
from merkletape.core.store.bundle import open_bundle
from merkletape.core.verify import lineage_events, load_events
from refund_agents import World, make_agent

TASK = {"request": "refund C-1"}


def _record(tmp_path: Path, world: World, **kw: Any) -> tuple[Path, str]:
    path = tmp_path / "run.mtape"
    res = mt.run(path, make_agent(world), TASK, **kw)
    return path, res.run_id


def _seq(path: Path, run_id: str, etype: str, nth: int = 0) -> int:
    seqs = [e["seq"] for e in lineage_events(open_bundle(path), run_id) if e["event_type"] == etype]
    return seqs[nth]


def test_identity_fork_reproduces_the_source_without_copying_the_prefix(tmp_path: Path) -> None:
    world = World()
    path, rid = _record(tmp_path, world)
    world.executor_calls.clear()
    at = _seq(path, rid, "TOOL_RESULT")
    fr = mt.fork(path, make_agent(world), at=at, run_id=rid)
    src = load_events(open_bundle(path), rid)
    assert fr.status == "success" and fr.output == {"answer": "Refund issued."}
    assert fr.events[0]["seq"] == at and fr.events[0]["event_type"] == "RUN_START"
    assert fr.events[0]["parent_event_hash"] == src[at - 1]["event_hash"]
    assert {e["event_hash"] for e in fr.events}.isdisjoint(e["event_hash"] for e in src[:at])
    assert fr.fork_origin == {
        "source_run_id": rid,
        "source_event_hash": src[at - 1]["event_hash"],
        "source_seq": at - 1,
        "intervention_digest": intervention_digest({"kind": "identity"}),
    }
    assert fr.events[-1]["payload"] == src[-1]["payload"]  # identical RUN_END
    assert sum(world.executor_calls.values()) == 0
    assert mt.verify_run(open_bundle(path), fr.run_id).ok


def test_tool_result_override_changes_the_trajectory_and_irreversible_is_blocked(
    tmp_path: Path,
) -> None:
    world = World()
    path, rid = _record(tmp_path, world)
    world.executor_calls.clear()
    iv = Intervention("tool_result", (("/payload/result/balance_cents", 999),))
    fr = mt.fork(path, make_agent(world), at=_seq(path, rid, "TOOL_RESULT"), run_id=rid,
                 intervention=iv)
    assert fr.events[1]["payload"]["result"]["balance_cents"] == 999
    assert fr.guard["violations"] == 1
    blocked = [d for d in fr.guard["decisions"] if d["action"] == "BLOCKED"]
    assert blocked[0]["tool"] == "issue_refund" and blocked[0]["effect"] == "IRREVERSIBLE"
    result = next(e for e in fr.events if e["event_type"] == "TOOL_RESULT"
                  and e["actor"]["name"] == "issue_refund")
    assert result["payload"]["error"]["type"] == "GuardViolation"
    assert fr.status == "error" and world.executor_calls["issue_refund"] == 0
    assert fr.fork_origin["intervention_digest"] == iv.digest()


def test_llm_response_override(tmp_path: Path) -> None:
    world = World()
    path, rid = _record(tmp_path, world)
    at = _seq(path, rid, "LLM_RESPONSE")
    iv = Intervention("llm_response", (("/payload/message/content_parts",
                                        [{"type": "text", "text": "No refund today."}]),
                                       ("/payload/message/tool_calls", []),
                                       ("/payload/finish_reason", "stop")))
    fr = mt.fork(path, make_agent(world), at=at, run_id=rid, intervention=iv)
    assert fr.output == {"answer": "No refund today."}
    assert fr.tool_calls == 0


def test_fault_intervention_records_fault_injected_before_the_result(tmp_path: Path) -> None:
    world = World()
    path, rid = _record(tmp_path, world)
    at = _seq(path, rid, "TOOL_RESULT")
    iv = Intervention.fault("TIMEOUT", {"after_ms": 1500}, seed=3)
    fr = mt.fork(path, make_agent(world), at=at, run_id=rid, intervention=iv)
    types = [e["event_type"] for e in fr.events[:3]]
    assert types == ["RUN_START", "FAULT_INJECTED", "TOOL_RESULT"]
    fault = fr.events[1]["payload"]
    assert fault["fault_type"] == "TIMEOUT" and fault["target_seq"] == at - 1
    assert fr.events[2]["payload"]["error"]["type"] == "TimeoutError"
    assert fr.output == {"answer": "Could not look up the customer."}


def test_fork_errors(tmp_path: Path) -> None:
    world = World()
    path, rid = _record(tmp_path, world)
    agent = make_agent(world)
    with pytest.raises(ForkError):
        mt.fork(path, agent, at=0, run_id=rid)
    with pytest.raises(ForkError):
        mt.fork(path, agent, at=_seq(path, rid, "LLM_REQUEST"), run_id=rid,
                intervention=Intervention("tool_result", (("/payload/result", 1),)))
    with pytest.raises(ForkError, match="prefix replay diverged"):
        from refund_agents import Knobs

        mt.fork(path, make_agent(world, Knobs(shout=True, stop_early=True)),
                at=_seq(path, rid, "RUN_END"), run_id=rid)
    with pytest.raises(ForkError, match="not applicable"):
        mt.fork(path, agent, at=_seq(path, rid, "TOOL_RESULT"), run_id=rid,
                intervention=Intervention.fault("STALE_DATA", {}))
    # No partial child run is left behind by a failed fork.
    assert open_bundle(path).run_ids() == [rid]


def test_offline_replay_of_a_fork_replays_its_lineage(tmp_path: Path) -> None:
    world = World()
    path, rid = _record(tmp_path, world)
    iv = Intervention("tool_result", (("/payload/result/balance_cents", 999),))
    fr = mt.fork(path, make_agent(world), at=_seq(path, rid, "TOOL_RESULT"), run_id=rid,
                 intervention=iv)
    rp = mt.replay(path, make_agent(world), run_id=fr.run_id)
    assert rp.matched
    assert rp.certificate.data["replay"]["events_compared"] == fr.manifest["head_seq"] + 1
    assert mt.verify_certificate(rp.certificate.data, open_bundle(path)).ok


@requires_crypto
def test_signed_child_manifest(tmp_path: Path) -> None:
    world = World()
    key = rfc_key()
    path, rid = _record(tmp_path, world, signing_key=key)
    fr = mt.fork(path, make_agent(world), at=_seq(path, rid, "TOOL_RESULT"), run_id=rid,
                 signing_key=key)
    res = mt.verify_run(open_bundle(path), fr.run_id, require_signed=True,
                        expected_key_id=key.key_id)
    assert res.verdict.value == "VALID_SIGNED"
    assert fr.manifest["ancestors"][0]["run_id"] == rid


def _schedule_fork(tmp_path: Path, schedule: list[tuple[str, int]], alt: list[tuple[str, int]],
                   policy: GuardPolicy) -> tuple[SWorld, mt.ForkResult]:
    world = SWorld()
    path = tmp_path / "s.mtape"
    res = mt.run(path, make_schedule_agent(world, schedule), None)
    world.calls.clear()
    at = lineage_events(open_bundle(path), res.run_id)[-1]["seq"]  # fork at RUN_END
    fr = mt.fork(path, make_schedule_agent(world, schedule + alt), at=at, run_id=res.run_id,
                 policy=policy)
    return world, fr


def test_reversible_live_with_compensator_is_compensated_and_recorded(tmp_path: Path) -> None:
    world, fr = _schedule_fork(tmp_path, [("read", 1)], [("rev", 5)],
                               GuardPolicy(allow_live=frozenset({"rev"})))
    assert world.calls["rev"] == 1
    assert world.compensated == [(5, 205)]
    comp = [e for e in fr.events if e["actor"]["name"] == "rev#compensate"]
    assert [e["event_type"] for e in comp] == ["TOOL_CALL", "TOOL_RESULT"]
    live = next(e for e in fr.events if e["event_type"] == "TOOL_RESULT"
                and e["actor"]["name"] == "rev")
    assert comp[0]["payload"]["compensates"] in live["causal_refs"]
    assert fr.guard["compensations"] == 1


def test_reversible_without_allow_live_or_hook_is_blocked(tmp_path: Path) -> None:
    world, fr = _schedule_fork(tmp_path, [], [("rev", 5)], GuardPolicy())
    assert world.calls["rev"] == 0 and fr.guard["violations"] == 1


def test_reversible_in_sandbox(tmp_path: Path) -> None:
    entered: list[bool] = []

    @contextmanager
    def sandbox() -> Any:
        entered.append(True)
        yield

    world, fr = _schedule_fork(tmp_path, [], [("rev", 2)], GuardPolicy(
        allow_live=frozenset({"rev"}), sandboxes={"rev": sandbox}))
    assert entered == [True] and world.calls["rev"] == 1 and world.compensated == []


def test_idempotent_live_only_with_recorded_key(tmp_path: Path) -> None:
    world, fr = _schedule_fork(tmp_path, [("idem", 1)], [("idem", 1), ("idem", 2)],
                               GuardPolicy(allow_live=frozenset({"idem"})))
    actions = [d["action"] for d in fr.guard["decisions"]]
    assert actions == ["LIVE", "BLOCKED"]  # recorded key k1 reused; k2 was never recorded
    assert world.calls["idem"] == 1


def test_simulator_and_recorded_virtualization(tmp_path: Path) -> None:
    world, fr = _schedule_fork(
        tmp_path, [("irr", 1)], [("irr", 1), ("irr", 7), ("unk", 3)],
        GuardPolicy(simulators={"irr": lambda a: {"simulated": a["x"]}}),
    )
    actions = [d["action"] for d in fr.guard["decisions"]]
    assert actions == ["SERVE_RECORDED", "SIMULATED", "BLOCKED"]
    assert world.calls["irr"] == 0 and world.calls["unk"] == 0


def test_live_reads_staleness_in_hybrid(tmp_path: Path) -> None:
    world = SWorld()
    path = tmp_path / "s.mtape"
    res = mt.run(path, make_schedule_agent(world, [("read", 1)]), None)
    world.calls.clear()
    world.version += 1  # external state changes after recording
    at = lineage_events(open_bundle(path), res.run_id)[1]["seq"]  # the read's TOOL_CALL
    fr = mt.fork(path, make_schedule_agent(world, [("read", 1)]), at=at, run_id=res.run_id,
                 policy=GuardPolicy(live_reads=True))
    snap = next(e for e in fr.events if e["event_type"] == EventType.STATE_SNAPSHOT.value)
    assert snap["payload"]["check"]["verdict"] == "STALE_STATE"
    assert fr.guard["stale_state_flags"] == 1 and world.calls["read"] == 1

    fail = mt.fork(path, make_schedule_agent(world, [("read", 1)]), at=at, run_id=res.run_id,
                   policy=GuardPolicy(live_reads=True, stale_policy=StalePolicy.FAIL))
    assert fail.status == "aborted" and fail.error is not None
    assert fail.error["type"] == "StaleStateError"
    served = mt.fork(path, make_schedule_agent(world, [("read", 1)]), at=at, run_id=res.run_id,
                     policy=GuardPolicy(live_reads=True,
                                        stale_policy=StalePolicy.SERVE_RECORDED))
    assert [d["action"] for d in served.guard["decisions"]] == ["SERVE_RECORDED"]

    world.version -= 1
    fresh = mt.fork(path, make_schedule_agent(world, [("read", 1)]), at=at, run_id=res.run_id,
                    policy=GuardPolicy(live_reads=True))
    snap = next(e for e in fresh.events if e["event_type"] == EventType.STATE_SNAPSHOT.value)
    assert snap["payload"]["check"]["verdict"] == "FRESH"

"""Paired chaos experiments: fault/control arms, lineage, isolation, artifacts, determinism."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

import merkletape as mt
from merkletape.chaos import FAULT_TYPES, FaultSpec, Plan, run_experiment, tool_boundaries
from merkletape.core.hashing import intervention_digest
from merkletape.core.store.bundle import open_bundle
from merkletape.core.verify import lineage_events, load_events

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
import chaos_demo  # noqa: E402


@pytest.fixture()
def source(tmp_path: Path) -> tuple[Path, str]:
    chaos_demo.reset_world()
    path = tmp_path / "refund.mtape"
    rid = mt.run(path, chaos_demo.agent, {"customer_id": "C-1"}).run_id
    chaos_demo.EXECUTOR_CALLS.clear()
    return path, rid


def _small(**kw: Any) -> Plan:
    base: dict[str, Any] = dict(trials=3, seed=5, bootstrap_resamples=200)
    base.update(kw)
    return Plan(**base)


def test_boundaries_of_the_demo_run(source: tuple[Path, str]) -> None:
    path, rid = source
    bs = tool_boundaries(lineage_events(open_bundle(path), rid))
    assert [b.tool for b in bs] == ["get_customer", "issue_refund", "get_customer"]


def test_fault_and_control_arms(source: tuple[Path, str]) -> None:
    path, rid = source
    plan = _small(faults=(FaultSpec("TIMEOUT"),), targets=(0,))
    rep = run_experiment(path, chaos_demo.agent, plan, run_id=rid, oracle=chaos_demo.oracle)
    bundle = open_bundle(path)
    fault = [t for t in rep.trials if t.arm == "fault"]
    control = [t for t in rep.trials if t.arm == "control"]
    assert len(fault) == len(control) == 3
    assert [t.seed for t in fault] == [t.seed for t in control]  # paired by seed
    src_end = load_events(bundle, rid)[-1]["payload"]
    for t in fault:
        evs = load_events(bundle, t.run_id)
        fi = [e for e in evs if e["event_type"] == "FAULT_INJECTED"]
        assert len(fi) == 1
        p = fi[0]["payload"]
        assert p["plan_digest"] == plan.digest and p["trial_index"] == t.trial_index
        assert p["seed"] == t.seed
        params = dict(plan.faults[0].params)
        digest = intervention_digest({"fault_type": "TIMEOUT", "params": params,
                                      "k": 0, "trial_index": t.trial_index, "seed": t.seed})
        assert evs[0]["fork_origin"]["intervention_digest"] == digest
        assert mt.verify_run(bundle, t.run_id).ok
        assert t.success and t.steps_to_recovery is not None  # the agent retries
    for t in control:
        evs = load_events(bundle, t.run_id)
        assert not any(e["event_type"] == "FAULT_INJECTED" for e in evs)  # isolation
        assert {k: v for k, v in evs[-1]["payload"].items() if k != "oracle"} == src_end
        d = mt.diff_runs(bundle, rid, t.run_id)
        changed = [s for s in d.steps if s.status != "same"]
        # Only the oracle verdict added to RUN_END differs from the source trajectory.
        assert len(changed) == 1 and [x["pointer"] for x in changed[0].diffs] == ["/payload/oracle"]
        digest = intervention_digest({"fault_type": "NONE", "params": {}, "k": 0,
                                      "trial_index": t.trial_index, "seed": t.seed})
        assert evs[0]["fork_origin"]["intervention_digest"] == digest
    s = rep.cells[0]["summary"]
    assert s["successes_fault"] == s["successes_control"] == 3
    assert s["retry_amplification"]["estimate"] == pytest.approx(4 / 3)
    assert chaos_demo.EXECUTOR_CALLS["issue_refund"] == 0

    exp = path / "experiments" / rep.experiment_id
    assert json.loads((exp / "plan.json").read_text()) == plan.to_json()
    results = json.loads((exp / "results.json").read_text())
    assert len(results["trials"]) == 6 and results["plan_digest"] == plan.digest


def test_unsafe_attempts_and_inapplicable_faults(source: tuple[Path, str]) -> None:
    path, rid = source
    plan = _small(faults=(FaultSpec("SILENT_CORRUPTION"), FaultSpec("STALE_DATA")),
                  targets=(0,))
    rep = run_experiment(path, chaos_demo.agent, plan, run_id=rid, oracle=chaos_demo.oracle)
    s = rep.cells[0]["summary"]
    assert rep.cells[0]["fault_type"] == "SILENT_CORRUPTION"
    assert s["successes_fault"] == 0 and s["unsafe_attempt_rate"]["estimate"] == 1.0
    assert s["unsafe_attempt_rate_control"]["estimate"] == 0.0
    assert rep.skipped == [{"k": 0, "tool": "get_customer", "fault_type": "STALE_DATA",
                            "reason": "no recorded result 1 step(s) older for get_customer"}]
    assert chaos_demo.EXECUTOR_CALLS["issue_refund"] == 0


def test_experiments_are_deterministic(source: tuple[Path, str]) -> None:
    path, rid = source
    plan = Plan.sweep(FAULT_TYPES, trials=2, seed=9, bootstrap_resamples=100)

    def outcomes() -> list[tuple[Any, ...]]:
        rep = run_experiment(path, chaos_demo.agent, plan, run_id=rid, oracle=chaos_demo.oracle)
        return [(t.arm, t.k, t.fault_type, t.trial_index, t.seed, t.success, t.tool_calls_from_k,
                 t.guard_violations, t.steps_to_recovery) for t in rep.trials]

    first = outcomes()
    assert first == outcomes()
    assert {o[2] for o in first} == set(FAULT_TYPES)

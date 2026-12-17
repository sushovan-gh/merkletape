"""Trajectory diff: shared prefix, first divergence, structured steps, text/json/md output."""

from __future__ import annotations

import json
from pathlib import Path

import merkletape as mt
from merkletape import Intervention
from merkletape.core.store.bundle import open_bundle
from merkletape.core.verify import lineage_events
from merkletape.runtime.diff import value_diffs
from refund_agents import World, make_agent

TASK = {"request": "refund C-1"}


def _setup(tmp_path: Path) -> tuple[Path, str, int]:
    world = World()
    path = tmp_path / "r.mtape"
    rid = mt.run(path, make_agent(world), TASK).run_id
    at = next(e["seq"] for e in lineage_events(open_bundle(path), rid)
              if e["event_type"] == "TOOL_RESULT")
    return path, rid, at


def test_identity_fork_has_no_divergence(tmp_path: Path) -> None:
    path, rid, at = _setup(tmp_path)
    fr = mt.fork(path, make_agent(World()), at=at, run_id=rid)
    d = mt.diff_runs(open_bundle(path), rid, fr.run_id)
    assert d.shared_prefix_len == at
    assert d.identical and d.first_divergence is None
    assert d.fork_points["B"][0]["source_run_id"] == rid
    assert d.summary_a["outcome"] == d.summary_b["outcome"]


def test_override_divergence_is_located_exactly(tmp_path: Path) -> None:
    path, rid, at = _setup(tmp_path)
    fr = mt.fork(path, make_agent(World()), at=at, run_id=rid,
                 intervention=Intervention("tool_result",
                                           (("/payload/result/balance_cents", 999),)))
    d = mt.diff_runs(open_bundle(path), rid, fr.run_id)
    fd = d.first_divergence
    assert fd is not None
    assert (fd["seq_a"], fd["seq_b"]) == (at, at + 1)  # the child's seq shifts by its RUN_START
    assert fd["event_type_a"] == fd["event_type_b"] == "TOOL_RESULT"
    first = next(s for s in d.steps if s.status != "same")
    assert first.diffs == ({"pointer": "/payload/result/balance_cents", "a": 1250, "b": 999},)
    assert d.summary_b["blocked_unsafe_actions"][0]["tool"] == "issue_refund"
    assert d.summary_a["outcome"]["status"] == "success"
    assert d.summary_b["outcome"]["status"] == "error"
    tools_b = [t["tool"] for t in d.summary_b["tool_calls"]]
    assert tools_b == ["issue_refund"]
    assert d.summary_b["tool_calls"][0]["guard"] == "BLOCKED"
    text = d.render_text()
    assert "first divergence" in text and "blocked unsafe action B" in text
    data = json.loads(json.dumps(d.to_dict()))
    assert data["first_divergence"]["seq_a"] == at
    assert "| step | status |" in d.render_md()


def test_fault_shows_in_diff(tmp_path: Path) -> None:
    path, rid, at = _setup(tmp_path)
    fr = mt.fork(path, make_agent(World()), at=at, run_id=rid,
                 intervention=Intervention.fault("RATE_LIMIT", {"retry_after_s": 2}, seed=1))
    d = mt.diff_runs(open_bundle(path), rid, fr.run_id)
    assert d.summary_b["faults_injected"][0]["fault_type"] == "RATE_LIMIT"
    assert any(s.status == "only_b" and s.b is not None and s.b["event_type"] == "FAULT_INJECTED"
               for s in d.steps)


def test_two_independent_recordings(tmp_path: Path) -> None:
    world = World()
    path = tmp_path / "r.mtape"
    a = mt.run(path, make_agent(world), TASK).run_id
    b = mt.run(path, make_agent(world), TASK).run_id
    d = mt.diff_runs(open_bundle(path), a, b)
    assert d.shared_prefix_len == 0  # different run_ids: no shared hashes
    assert d.first_divergence is not None  # the clock read and refund state differ


def test_value_diffs() -> None:
    assert value_diffs({"a": 1, "b": [1, 2]}, {"a": 1, "b": [1, 3], "c": 0}) == [
        {"pointer": "/b/1", "a": 2, "b": 3},
        {"pointer": "/c", "a": None, "b": 0, "only": "b"},
    ]
    assert value_diffs(1, 1.0) == [{"pointer": "/", "a": 1, "b": 1.0}]

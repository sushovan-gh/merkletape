"""Real-SDK integration tests: the three canonical workloads under raw MCP, LangGraph and the
OpenAI Agents SDK (scripted models behind each framework's own model interface)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

import merkletape as mt
from merkletape.adapters.base import ADAPTER_PACKAGES, adapter_packages
from merkletape.core.store.bundle import open_bundle
from merkletape.core.verify import load_events
from merkletape.runtime.guarded import Intervention

_MODULES = {"mcp": "mcp", "langgraph": "langgraph", "openai_agents": "agents"}
FRAMEWORKS = [
    pytest.param(fw, marks=pytest.mark.skipif(importlib.util.find_spec(mod) is None,
                                              reason=f"{fw} extra not installed"))
    for fw, mod in _MODULES.items()
]
WORKLOADS = ["w1_retrieval", "w2_refund", "w3_parallel"]
TASK = {"request": "test"}


def _make(fw: str, workload: str, **knobs: Any) -> Any:
    from merkletape.bench.frameworks import make_agent
    from merkletape.bench.workloads import Knobs

    return make_agent(fw, workload, Knobs(**knobs))


def _record(tmp: Path, fw: str, workload: str, **knobs: Any) -> tuple[Path, Any, Any]:
    agent, wl, _ = _make(fw, workload, **knobs)
    path = tmp / f"{fw}-{workload}.mtape"
    res = mt.run(path, agent, TASK, packages=adapter_packages(fw), adapter=fw)
    assert wl.oracle(res.output), res.output
    return path, res, load_events(open_bundle(path), res.run_id)


def _verdict(cert: mt.ReplayCertificate) -> tuple[str, int | None, str | None]:
    d = cert.divergence
    return (cert.data["verdict"], d["first_divergent_seq"] if d else None,
            d["divergence_reason"] if d else None)


@pytest.mark.parametrize("workload", WORKLOADS)
@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_record_replay_offline(tmp_path: Path, fw: str, workload: str) -> None:
    path, res, events = _record(tmp_path, fw, workload)
    agent, wl, stats = _make(fw, workload)
    rep = mt.replay(path, agent, store=False)
    assert rep.matched, _verdict(rep.certificate)
    assert rep.output == res.output
    assert wl.executor_calls == 0 and stats["model_calls"] == 0
    assert stats.get("connections", 0) == 0
    assert [e["event_hash"] for e in rep.actual] == [e["event_hash"] for e in events]
    assert res.manifest["environment_fingerprint"]["adapter"] == fw
    manifest_pk = res.manifest["environment_fingerprint"]["packages"]
    for pkg in ADAPTER_PACKAGES[fw]:
        assert manifest_pk[pkg] != "not-installed"


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_fault_fork_never_runs_irreversible(tmp_path: Path, fw: str) -> None:
    path, _, events = _record(tmp_path, fw, "w2_refund")
    at = next(e["seq"] for e in events
              if e["event_type"] == "TOOL_RESULT" and e["actor"]["name"] == "issue_refund")
    agent, wl, _ = _make(fw, "w2_refund")
    fk = mt.fork(path, agent, at=at, intervention=Intervention.fault("TIMEOUT", {}, k=0, seed=1))
    assert wl.world.calls.get("issue_refund", 0) == 0
    child = load_events(open_bundle(path), fk.run_id)
    guarded = [e["payload"]["guard"] for e in child
               if e["event_type"] == "TOOL_RESULT" and "guard" in e["payload"]
               and e["actor"]["name"] == "issue_refund"]
    assert guarded and all(g["action"] == "BLOCKED" for g in guarded)
    assert fk.output == {"answer": "Refund blocked by policy."}


@pytest.mark.parametrize("fw", FRAMEWORKS)
@pytest.mark.parametrize("gather", [False, True], ids=["fanout", "agent_gather"])
def test_concurrent_order_is_reimposed(tmp_path: Path, fw: str, gather: bool) -> None:
    path, _, events = _record(tmp_path, fw, "w3_parallel", agent_gather=gather)
    calls = [e["actor"]["call_id"] for e in events
             if e["event_type"] == "TOOL_CALL" and e["actor"]["name"] == "lookup_price"]
    results = [e["actor"]["call_id"] for e in events
               if e["event_type"] == "TOOL_RESULT" and e["actor"]["name"] == "lookup_price"]
    assert sorted(calls) == sorted(results) and calls != results  # completed out of order
    agent, _, _ = _make(fw, "w3_parallel", agent_gather=gather)
    assert mt.replay(path, agent, store=False).matched
    loose = mt.replay(path, agent, store=False, reimpose_order=False)
    assert _verdict(loose.certificate)[2] == "ORDERING_DIVERGENCE"


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_sdk_drift_is_typed(tmp_path: Path, fw: str) -> None:
    path, _, events = _record(tmp_path, fw, "w2_refund")
    first_llm = next(e["seq"] for e in events if e["event_type"] == "LLM_REQUEST")
    agent, _, _ = _make(fw, "w2_refund", drift=True)
    pk = adapter_packages(fw)
    main = next(iter(pk))
    rep = mt.replay(path, agent, store=False, packages={**pk, main: "999.0.0"})
    assert _verdict(rep.certificate) == ("DIVERGED", first_llm, "SDK_DRIFT")


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_tool_schema_drift(tmp_path: Path, fw: str) -> None:
    path, res, events = _record(tmp_path, fw, "w2_refund")
    agent, wl, _ = _make(fw, "w2_refund", schema_drift=True)
    if fw == "mcp":
        # offline replay serves the recorded catalog; drift shows against the live server
        listed = next(e["seq"] for e in events
                      if e["event_type"] == "TOOL_RESULT" and e["actor"]["name"]
                      == "mcp:tools/list")
        sh = mt.shadow(path, agent, run_id=res.run_id, store=False)
        assert _verdict(sh.certificate) == ("DIVERGED", listed, "SDK_DRIFT")
    else:
        call = next(e["seq"] for e in events
                    if e["event_type"] == "TOOL_CALL" and e["actor"]["name"] == "get_customer")
        rep = mt.replay(path, agent, store=False)
        assert _verdict(rep.certificate) == ("DIVERGED", call, "SDK_DRIFT")


@pytest.mark.parametrize("fw", [p for p in FRAMEWORKS if p.values[0] != "openai_agents"])
def test_streaming_is_assembled_and_digested(tmp_path: Path, fw: str) -> None:
    path, res, events = _record(tmp_path, fw, "w1_retrieval", stream=True, chunk_size=4)
    streams = [e["obs"]["info"]["stream"] for e in events
               if e["event_type"] == "LLM_RESPONSE" and "info" in e.get("obs", {})]
    assert streams and all(s["chunk_digest"].startswith("sha256:") for s in streams)
    agent, _, _ = _make(fw, "w1_retrieval", stream=True, chunk_size=4)
    assert mt.replay(path, agent, store=False).matched
    # different live chunk boundaries: same hashed trajectory
    agent7, _, _ = _make(fw, "w1_retrieval", stream=True, chunk_size=7)
    assert mt.shadow(path, agent7, run_id=res.run_id, store=False).certificate.data[
        "verdict"] == "MATCH"


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="mcp extra not installed")
def test_mcp_jsonrpc_ids_and_session_ids_are_not_hashed(tmp_path: Path) -> None:
    path, res, events = _record(tmp_path, "mcp", "w2_refund", jsonrpc=True)
    agent, wl, stats = _make("mcp", "w2_refund", jsonrpc=True)
    rep = mt.replay(path, agent, store=False)
    assert rep.matched and wl.executor_calls == 0 and stats.get("connections", 0) == 0
    for e in events:
        if e["event_type"] == "TOOL_RESULT":
            assert "_meta" not in str(e["payload"])
    sh = mt.shadow(path, agent, run_id=res.run_id, store=False)
    assert sh.certificate.data["verdict"] == "MATCH"


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="mcp extra not installed")
def test_mcp_effect_mapping() -> None:
    from merkletape.adapters.mcp import effect_from_annotations
    from merkletape.core.events import Effect

    assert effect_from_annotations({"readOnlyHint": True}) is Effect.READ_ONLY
    assert effect_from_annotations(
        {"idempotentHint": True, "destructiveHint": False}) is Effect.IDEMPOTENT
    assert effect_from_annotations({"idempotentHint": True}) is Effect.IRREVERSIBLE
    assert effect_from_annotations({"destructiveHint": False}) is Effect.IRREVERSIBLE
    assert effect_from_annotations(None) is Effect.IRREVERSIBLE
    from mcp.types import ToolAnnotations

    assert effect_from_annotations(
        ToolAnnotations.model_validate({"read_only_hint": True})) is Effect.READ_ONLY

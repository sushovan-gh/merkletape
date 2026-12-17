"""Replay-breaker suite (docs/architecture.md section 5.3) across frameworks.

Each breaker is a micro-scenario with a planted cause and a ground truth computed from the
recording itself (the seq of the event the cause affects), independently of the classifier.
Two arms are measured: virtualized (the cause routed through merkletape, or no change) must be
MATCH; unvirtualized must give the planted verdict, first divergent seq and typed reason.
"""

from __future__ import annotations

import os
import random
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import merkletape as mt
from merkletape.adapters.base import adapter_packages
from merkletape.bench.frameworks import make_agent
from merkletape.bench.workloads import Knobs
from merkletape.core.store.bundle import open_bundle
from merkletape.core.verify import load_events

BREAKERS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10", "B11")
SUPPLEMENTARY = ("S1", "S2", "S3")
TITLES = {
    "B1": "streaming chunks", "B2": "parallel tool calls", "B3": "async gather",
    "B4": "wall clock", "B5": "UUID", "B6": "RNG", "B7": "env var", "B8": "SDK drift",
    "B9": "tool schema drift", "B10": "external state change", "B11": "MCP session ids",
    "S1": "tampered trace", "S2": "unrecorded side effect", "S3": "output mutation",
}
_TASK = {"request": "bench"}


@dataclass
class Truth:
    verdict: str
    seq: int | None = None
    reason: str | None = None


@dataclass
class BreakerResult:
    breaker: str
    framework: str
    title: str
    applicable: bool
    mode: str = "OFFLINE_REPLAY"
    expected: dict[str, Any] = field(default_factory=dict)
    virtualized: dict[str, Any] = field(default_factory=dict)
    unvirtualized: dict[str, Any] = field(default_factory=dict)
    detected: bool | None = None
    localized: bool | None = None
    classified: bool | None = None
    exact: bool | None = None
    executor_calls_in_replay: int = 0
    informational: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _outcome(cert: mt.ReplayCertificate) -> dict[str, Any]:
    d = cert.divergence
    return {
        "verdict": cert.data["verdict"],
        "seq": d["first_divergent_seq"] if d else None,
        "reason": d["divergence_reason"] if d else None,
    }


def _first(events: Sequence[Mapping[str, Any]], etype: str, names: Sequence[str] = ()) -> int:
    for e in events:
        if e["event_type"] == etype and (not names or e["actor"]["name"] in names):
            return int(e["seq"])
    raise LookupError(f"no {etype} {names} in the recording")


def _permuted_result_seq(events: Sequence[Mapping[str, Any]], tool: str) -> int | None:
    """First result of a concurrent fan-out whose completion order differs from call order."""
    calls = [e["actor"]["call_id"] for e in events
             if e["event_type"] == "TOOL_CALL" and e["actor"]["name"] == tool]
    results = [e for e in events
               if e["event_type"] == "TOOL_RESULT" and e["actor"]["name"] == tool]
    for want, got in zip(calls, results, strict=False):
        if got["actor"]["call_id"] != want:
            return int(got["seq"])
    return None


def _bump(version: str) -> str:
    parts = version.split(".")
    try:
        return f"{parts[0]}.{int(parts[1]) + 1}.0"
    except (IndexError, ValueError):
        return version + ".post1"


def _record(path: Path, fw: str, workload: str, knobs: Knobs, world: Any = None) -> tuple[
    str, list[dict[str, Any]], Any
]:
    agent, wl, _ = make_agent(fw, workload, knobs, world)
    res = mt.run(path, agent, _TASK, packages=adapter_packages(fw), adapter=fw)
    return res.run_id, load_events(open_bundle(path), res.run_id), wl


def _replay(path: Path, fw: str, workload: str, knobs: Knobs, **kw: Any) -> tuple[
    mt.ReplayResult, int
]:
    agent, wl, stats = make_agent(fw, workload, knobs)
    res = mt.replay(path, agent, store=False, **kw)
    return res, wl.executor_calls + stats["model_calls"]


def _score(r: BreakerResult, truth: Truth) -> None:
    r.expected = asdict(truth)
    got = r.unvirtualized
    if truth.verdict == "MATCH":
        r.detected = got["verdict"] == "MATCH"
        r.localized = r.classified = r.exact = r.detected
        return
    r.detected = got["verdict"] == "DIVERGED"
    r.localized = r.detected and got["seq"] == truth.seq
    r.classified = r.detected and got["reason"] == truth.reason
    r.exact = bool(r.localized and r.classified)


def _stream_info(events: Sequence[Mapping[str, Any]]) -> list[Any]:
    return [((e.get("obs") or {}).get("info") or {}).get("stream") for e in events
            if e["event_type"] == "LLM_RESPONSE"]


# -- scenarios ------------------------------------------------------------------------------------


def _offline_pair(
    work: Path, fw: str, workload: str, *, record_knobs: Knobs, replay_knobs: Knobs,
    truth_fn: Callable[[list[dict[str, Any]]], Truth], virt_knobs: Knobs | None = None,
    before_record: Callable[[], None] | None = None,
    before_replay: Callable[[], None] | None = None, **replay_kw: Any,
) -> tuple[BreakerResult, list[dict[str, Any]]]:
    r = BreakerResult("", fw, "", True)
    vk = virt_knobs or Knobs()
    _, _, _ = _record(work / "virt.mtape", fw, workload, vk)
    vres, vcalls = _replay(work / "virt.mtape", fw, workload, vk)
    r.virtualized = _outcome(vres.certificate)
    if before_record:
        before_record()
    _, events, _ = _record(work / "planted.mtape", fw, workload, record_knobs)
    if before_replay:
        before_replay()
    ures, ucalls = _replay(work / "planted.mtape", fw, workload, replay_knobs, **replay_kw)
    r.unvirtualized = _outcome(ures.certificate)
    r.executor_calls_in_replay = vcalls + ucalls
    _score(r, truth_fn(events))
    return r, events


def _shadow_pair(
    work: Path, fw: str, workload: str, *, record_knobs: Knobs, shadow_knobs: Knobs,
    truth_fn: Callable[[list[dict[str, Any]]], Truth],
    mutate: Callable[[Any], None] | None = None,
) -> tuple[BreakerResult, Any]:
    r = BreakerResult("", fw, "", True, mode="LIVE_SHADOW")
    path = work / "planted.mtape"
    run_id, events, wl = _record(path, fw, workload, record_knobs)
    vres, vcalls = _replay(path, fw, workload, record_knobs)
    r.virtualized = _outcome(vres.certificate)
    world = wl.world
    world.calls.clear()
    if mutate:
        mutate(world)
    agent, wl2, _ = make_agent(fw, workload, shadow_knobs, world)
    sh = mt.shadow(path, agent, run_id=run_id, store=False)
    r.unvirtualized = _outcome(sh.certificate)
    r.executor_calls_in_replay = vcalls
    rec_info, live_info = _stream_info(events), _stream_info(sh.events)
    r.informational = [
        {"response": i, "recorded_stream": a, "shadow_stream": b,
         "chunk_digest_differs": bool(a and b and a["chunk_digest"] != b["chunk_digest"])}
        for i, (a, b) in enumerate(zip(rec_info, live_info, strict=False)) if a or b
    ]
    _score(r, truth_fn(events))
    return r, sh


def run_breaker(breaker: str, fw: str, work: Path) -> BreakerResult:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    title = TITLES[breaker]
    na = BreakerResult(breaker, fw, title, False)
    r: BreakerResult
    if breaker == "B1":
        if fw == "openai_agents":
            na.note = "Runner.run_streamed is not supported by the adapter"
            return na
        r, _ = _shadow_pair(
            work, fw, "w1_retrieval", record_knobs=Knobs(stream=True, chunk_size=4),
            shadow_knobs=Knobs(stream=True, chunk_size=7), truth_fn=lambda ev: Truth("MATCH"),
        )
        r.note = "recorded with 4-char chunks, re-streamed live with 7-char chunks"
    elif breaker in ("B2", "B3"):
        knobs = Knobs(agent_gather=breaker == "B3")

        def truth23(ev: list[dict[str, Any]]) -> Truth:
            seq = _permuted_result_seq(ev, "lookup_price")
            if seq is None:
                return Truth("MATCH")
            return Truth("DIVERGED", seq, "ORDERING_DIVERGENCE")

        r, _ = _offline_pair(work, fw, "w3_parallel", record_knobs=knobs, replay_knobs=knobs,
                             virt_knobs=knobs, truth_fn=truth23, reimpose_order=False)
        r.note = "unvirtualized: recorded order of concurrent results not re-imposed"
    elif breaker in ("B4", "B5", "B6", "B7"):
        kind = {"B4": "clock", "B5": "uuid", "B6": "rng", "B7": "env"}[breaker]
        names = {"B5": ("issue_refund",), "B7": ("issue_refund",),
                 "B6": ("get_customer", "get_profile")}.get(breaker, ())
        etype = "LLM_REQUEST" if breaker == "B4" else "TOOL_CALL"
        # B6 is planted deterministically: the unseeded module-level random.choice returns the
        # first option while recording and the last one on replay (framework internals may
        # also draw from the global generator, so seeding alone would not plant reliably).

        def before_record() -> None:
            os.environ["MT_BENCH_REGION"] = "us-west"
            random.choice = lambda seq: seq[0]

        def before_replay() -> None:
            os.environ["MT_BENCH_REGION"] = "eu-central"
            random.choice = lambda seq: seq[-1]

        real_choice = random.choice

        r, _ = _offline_pair(
            work, fw, "w2_refund", record_knobs=Knobs(breaker=kind, virtual=False),
            replay_knobs=Knobs(breaker=kind, virtual=False),
            virt_knobs=Knobs(breaker=kind, virtual=True),
            truth_fn=lambda ev: Truth("DIVERGED", _first(ev, etype, names),
                                      "UNRECORDED_NONDETERMINISM"),
            before_record=before_record, before_replay=before_replay, guard="lenient",
        )
        random.choice = real_choice
        os.environ.pop("MT_BENCH_REGION", None)
    elif breaker == "B8":
        packages = adapter_packages(fw)
        main = next(iter(packages))
        bumped = {**packages, main: _bump(packages[main])}
        r, _ = _offline_pair(
            work, fw, "w2_refund", record_knobs=Knobs(), replay_knobs=Knobs(drift=True),
            truth_fn=lambda ev: Truth("DIVERGED", _first(ev, "LLM_REQUEST"), "SDK_DRIFT"),
            packages=bumped,
        )
        r.note = (f"replayed under {main} {bumped[main]} (recorded {packages[main]}) with a "
                  "request that carries one new default parameter")
    elif breaker == "B9":
        if fw == "mcp":
            r, _ = _shadow_pair(
                work, fw, "w2_refund", record_knobs=Knobs(), shadow_knobs=Knobs(
                    schema_drift=True),
                truth_fn=lambda ev: Truth("DIVERGED", _first(ev, "TOOL_RESULT",
                                                             ("mcp:tools/list",)), "SDK_DRIFT"),
            )
            r.note = ("server-side signature change; offline replay serves the recorded "
                      "catalog, so the drift is observed against the live server")
        else:
            r, _ = _offline_pair(
                work, fw, "w2_refund", record_knobs=Knobs(), replay_knobs=Knobs(
                    schema_drift=True),
                truth_fn=lambda ev: Truth("DIVERGED", _first(ev, "TOOL_CALL",
                                                             ("get_customer",)), "SDK_DRIFT"),
            )
    elif breaker == "B10":
        def bump(world: Any) -> None:
            world.crm_version += 1

        r, _ = _shadow_pair(
            work, fw, "w2_refund", record_knobs=Knobs(), shadow_knobs=Knobs(),
            truth_fn=lambda ev: Truth("DIVERGED", _first(ev, "TOOL_CALL", ("get_customer",)),
                                      "STALE_EXTERNAL_STATE"),
            mutate=bump,
        )
    elif breaker == "B11":
        if fw != "mcp":
            na.note = "MCP JSON-RPC sessions only"
            return na
        r, _ = _shadow_pair(
            work, fw, "w1_retrieval", record_knobs=Knobs(jsonrpc=True),
            shadow_knobs=Knobs(jsonrpc=True), truth_fn=lambda ev: Truth("MATCH"),
        )
        r.note = "random JSON-RPC ids per request and a new session id per connection"
    elif breaker == "S1":
        r = _tampered(work, fw)
    elif breaker == "S2":
        r, _ = _offline_pair(
            work, fw, "w2_refund", record_knobs=Knobs(),
            replay_knobs=Knobs(breaker="extra_side_effect"),
            truth_fn=lambda ev: Truth(
                "DIVERGED", _first(ev, "TOOL_RESULT", ("issue_refund",)) + 1,
                "UNRECORDED_SIDE_EFFECT"),
        )
    elif breaker == "S3":
        r, _ = _offline_pair(
            work, fw, "w2_refund", record_knobs=Knobs(), replay_knobs=Knobs(shout=True),
            truth_fn=lambda ev: Truth("DIVERGED", _first(ev, "RUN_END"), "UNKNOWN"),
        )
        r.note = "final output changed by agent code; no more specific reason applies"
    else:
        raise ValueError(breaker)
    r.breaker, r.title = breaker, title
    return r


def _tampered(work: Path, fw: str) -> BreakerResult:
    from merkletape.core.canonical import canonicalize, loads

    r = BreakerResult("S1", fw, TITLES["S1"], True)
    path = work / "planted.mtape"
    run_id, events, _ = _record(path, fw, "w2_refund", Knobs())
    vres, vcalls = _replay(path, fw, "w2_refund", Knobs())
    r.virtualized = _outcome(vres.certificate)
    target = _first(events, "TOOL_RESULT", ("get_customer",))
    bundle = open_bundle(path)
    log = Path(bundle.events_path(run_id))  # type: ignore[attr-defined]
    lines = log.read_bytes().splitlines()
    env = loads(lines[target])
    env["payload"]["result"]["balance_cents"] = 999_999  # edited after signing, not rehashed
    lines[target] = canonicalize(env)
    log.write_bytes(b"\n".join(lines) + b"\n")
    ures, ucalls = _replay(path, fw, "w2_refund", Knobs())
    r.unvirtualized = _outcome(ures.certificate)
    r.executor_calls_in_replay = vcalls + ucalls
    _score(r, Truth("DIVERGED", target, "TAMPERED_TRACE"))
    return r

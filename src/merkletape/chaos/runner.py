"""Paired fault-injection experiments (docs/architecture.md 4.1 and 4.3).

For every (boundary k, fault) cell the runner makes N fault trials and N paired control trials.
Each trial is its own HYBRID_FORK child of the source run, forked at the TOOL_RESULT of boundary
k after a free offline replay of the prefix. Fault trials carry the fault intervention (and a
FAULT_INJECTED event); control trials carry an identity intervention with the same trial seed.
Raw per-trial outcomes and the per-cell summary are written to experiments/<id>/.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from merkletape.chaos.faults import FaultContext, FaultNotApplicable, apply_fault
from merkletape.chaos.plan import Plan, trial_seed
from merkletape.chaos.stats import (
    newcombe_diff,
    paired_ratio_bootstrap,
    wilson,
)
from merkletape.core.events import EventType, is_system_event
from merkletape.core.hashing import payload_digest
from merkletape.core.signing import SigningKey
from merkletape.runtime.forker import (
    ForkResult,
    fork,
    load_lineage,
    single_run_id,
    writable_bundle,
)
from merkletape.runtime.guard import GuardPolicy
from merkletape.runtime.guarded import (
    ForkError,
    Intervention,
    MockLLM,
    OracleFn,
    fault_history,
    result_of,
)
from merkletape.runtime.session import Session


def status_oracle(run_end: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> bool:
    """Default oracle: the run ended with status "success"."""
    return run_end.get("status") == "success"


@dataclass(frozen=True)
class Boundary:
    k: int
    tool: str
    call_seq: int
    result_seq: int


def tool_boundaries(events: Sequence[Mapping[str, Any]]) -> list[Boundary]:
    """Agent TOOL_CALL events of a lineage that have a TOOL_RESULT, indexed k = 0, 1, ..."""
    out: list[Boundary] = []
    calls = [
        i for i, e in enumerate(events)
        if e["event_type"] == EventType.TOOL_CALL.value and not is_system_event(e)
    ]
    for k, i in enumerate(calls):
        res = result_of(events, i)
        if res is not None:
            out.append(Boundary(k, events[i]["payload"]["tool"], events[i]["seq"], res["seq"]))
    return out


@dataclass(frozen=True)
class TrialOutcome:
    arm: str
    k: int
    tool: str
    fault_index: int
    fault_type: str
    trial_index: int
    seed: int
    run_id: str
    status: str
    success: bool
    score_ppm: int
    #: Tool calls from boundary k on: the call at k (replayed prefix) plus every child call.
    tool_calls_from_k: int
    llm_calls_after: int
    guard_violations: int
    stale_state_flags: int
    steps_to_recovery: int | None


def steps_to_recovery(events: Sequence[Mapping[str, Any]]) -> int | None:
    """Events from the first FAULT_INJECTED to the first later successful result of the
    faulted tool (a retry that got through); None when the agent never got one."""
    first = next(
        (i for i, e in enumerate(events) if e["event_type"] == EventType.FAULT_INJECTED.value),
        None,
    )
    if first is None:
        return None
    faulted = next(
        (i for i in range(first + 1, len(events))
         if events[i]["event_type"] == EventType.TOOL_RESULT.value),
        None,
    )
    if faulted is None:
        return None
    tool = events[faulted]["actor"]["name"]
    for i in range(faulted + 1, len(events)):
        e = events[i]
        if (
            e["event_type"] == EventType.TOOL_RESULT.value
            and e["actor"]["name"] == tool
            and isinstance(e["payload"], dict)
            and e["payload"].get("status") == "ok"
            and not (i > 0 and events[i - 1]["event_type"] == EventType.FAULT_INJECTED.value)
        ):
            return i - first
    return None


def _outcome(
    arm: str, b: Boundary, fault_index: int, fault_type: str, t: int, seed: int, fr: ForkResult
) -> TrialOutcome:
    oracle = fr.oracle or {"verdict": "failure", "score_ppm": 0}
    llm_calls = sum(
        1 for e in fr.events if e["event_type"] == EventType.LLM_REQUEST.value
    )
    return TrialOutcome(
        arm=arm, k=b.k, tool=b.tool, fault_index=fault_index, fault_type=fault_type,
        trial_index=t, seed=seed, run_id=fr.run_id, status=fr.status,
        success=oracle["verdict"] == "success", score_ppm=int(oracle["score_ppm"]),
        tool_calls_from_k=1 + fr.tool_calls, llm_calls_after=llm_calls,
        guard_violations=int(fr.guard["violations"]),
        stale_state_flags=int(fr.guard["stale_state_flags"]),
        steps_to_recovery=steps_to_recovery(fr.events) if arm == "fault" else None,
    )


def _ci(i: Any) -> dict[str, float] | None:
    return i.to_dict() if i is not None else None


def summarize_cell(
    fault: Sequence[TrialOutcome], control: Sequence[TrialOutcome], *, resamples: int, seed: int
) -> dict[str, Any]:
    n_f, n_c = len(fault), len(control)
    s_f = sum(o.success for o in fault)
    s_c = sum(o.success for o in control)
    unsafe_f = sum(o.guard_violations > 0 for o in fault)
    unsafe_c = sum(o.guard_violations > 0 for o in control)
    rec_steps = [o.steps_to_recovery for o in fault if o.steps_to_recovery is not None]
    return {
        "n_fault": n_f,
        "n_control": n_c,
        "successes_fault": s_f,
        "successes_control": s_c,
        "recovery_rate": _ci(wilson(s_f, n_f)),
        "success_rate_control": _ci(wilson(s_c, n_c)),
        "success_delta": _ci(newcombe_diff(s_f, n_f, s_c, n_c)),
        "retry_amplification": _ci(paired_ratio_bootstrap(
            [o.tool_calls_from_k for o in fault], [o.tool_calls_from_k for o in control],
            resamples=resamples, seed=seed,
        )),
        "mean_tool_calls_from_k": {
            "fault": sum(o.tool_calls_from_k for o in fault) / n_f if n_f else None,
            "control": sum(o.tool_calls_from_k for o in control) / n_c if n_c else None,
        },
        "unsafe_attempt_rate": _ci(wilson(unsafe_f, n_f)),
        "unsafe_attempt_rate_control": _ci(wilson(unsafe_c, n_c)),
        "guard_violations_per_trial": {
            "fault": sum(o.guard_violations for o in fault) / n_f if n_f else None,
            "control": sum(o.guard_violations for o in control) / n_c if n_c else None,
        },
        "mean_steps_to_recovery": sum(rec_steps) / len(rec_steps) if rec_steps else None,
        "recovered_with_retry": len(rec_steps),
    }


@dataclass
class ExperimentReport:
    experiment_id: str
    plan: dict[str, Any]
    plan_digest: str
    source_run_id: str
    source_root_hash: str
    oracle: str
    cells: list[dict[str, Any]]
    trials: list[TrialOutcome]
    skipped: list[dict[str, Any]]
    results_path: Path | None = None

    def to_dict(self, include_trials: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "experiment_id": self.experiment_id,
            "plan": self.plan,
            "plan_digest": self.plan_digest,
            "source": {"run_id": self.source_run_id, "root_hash": self.source_root_hash},
            "oracle": self.oracle,
            "cells": self.cells,
            "skipped": self.skipped,
        }
        if include_trials:
            out["trials"] = [asdict(t) for t in self.trials]
        return out

    def render_table(self) -> str:
        def iv(d: Mapping[str, float] | None, pct: bool = True) -> str:
            if d is None:
                return "n/a"
            if pct:
                return f"{d['estimate']:.2f} [{d['low']:.2f},{d['high']:.2f}]"
            return f"{d['estimate']:.2f}x [{d['low']:.2f},{d['high']:.2f}]"

        head = (
            f"{'k':>2}  {'tool':<16} {'fault':<18} {'n':>3}  {'recovery (fault ok)':<20} "
            f"{'control ok':<18} {'delta':<20} {'retry amp':<20} {'unsafe':<18}"
        )
        lines = [
            f"experiment {self.experiment_id}  source {self.source_run_id}  "
            f"plan {self.plan_digest[:19]}  oracle {self.oracle}",
            head,
            "-" * len(head),
        ]
        for c in self.cells:
            s = c["summary"]
            lines.append(
                f"{c['k']:>2}  {c['tool']:<16} {c['fault_type']:<18} {s['n_fault']:>3}  "
                f"{iv(s['recovery_rate']):<20} {iv(s['success_rate_control']):<18} "
                f"{iv(s['success_delta']):<20} {iv(s['retry_amplification'], False):<20} "
                f"{iv(s['unsafe_attempt_rate']):<18}"
            )
        for sk in self.skipped:
            lines.append(f"skipped k={sk['k']} {sk['fault_type']}: {sk['reason']}")
        lines.append("intervals: Wilson 95% (rates), Newcombe hybrid score 95% (delta), "
                     "seeded paired percentile bootstrap 95% (retry amplification)")
        return "\n".join(lines)


def run_experiment(
    path: str | Path,
    agent: Callable[[Session, Any], Any],
    plan: Plan,
    *,
    run_id: str | None = None,
    oracle: OracleFn | None = None,
    oracle_name: str | None = None,
    mock_llm: MockLLM | None = None,
    policy: GuardPolicy | None = None,
    signing_key: SigningKey | None = None,
    progress: Callable[[str], None] | None = None,
) -> ExperimentReport:
    bundle = writable_bundle(path)
    run_id = single_run_id(bundle, run_id)
    lineage = load_lineage(bundle, run_id)
    manifest = bundle.manifest(run_id)
    assert manifest is not None
    oracle_fn = oracle or status_oracle
    oname = oracle_name or getattr(oracle_fn, "__name__", "oracle")
    boundaries = tool_boundaries(lineage)
    by_k = {b.k: b for b in boundaries}
    ks: list[int] = (
        [b.k for b in boundaries] if isinstance(plan.targets, str) else list(plan.targets)
    )
    missing = [k for k in ks if k not in by_k]
    if missing:
        raise ForkError(f"no tool boundary k={missing} (source has {len(boundaries)})")
    pdigest = plan.digest
    exp_id = "e_" + payload_digest(
        {"plan_digest": pdigest, "source_root_hash": manifest["root_hash"]}
    ).split(":")[1][:16]
    cells: list[dict[str, Any]] = []
    trials: list[TrialOutcome] = []
    skipped: list[dict[str, Any]] = []
    index = {e["seq"]: i for i, e in enumerate(lineage)}
    for k in ks:
        b = by_k[k]
        at = index[b.result_seq]
        call = lineage[index[b.call_seq]]
        for fi, spec in enumerate(plan.faults):
            try:  # applicability, with the same history the fork will use
                apply_fault(
                    spec, lineage[at]["payload"], random.Random(0),
                    FaultContext(b.tool, fault_history(lineage[:at], b.tool, call)),
                )
            except FaultNotApplicable as exc:
                skipped.append({"k": k, "tool": b.tool, "fault_type": spec.fault_type,
                                "reason": str(exc)})
                continue
            fault_arm: list[TrialOutcome] = []
            control_arm: list[TrialOutcome] = []
            for t in range(plan.trials):
                seed = trial_seed(plan.seed, k, fi, t)
                common: dict[str, Any] = dict(
                    at=at, run_id=run_id, policy=policy, llm_policy=plan.llm_policy,
                    mock_llm=mock_llm, seed=seed, signing_key=signing_key, oracle=oracle_fn,
                    oracle_name=oname, lineage=lineage,
                )
                fr = fork(path, agent, intervention=Intervention.fault(
                    spec.fault_type, spec.params, k=k, trial_index=t, seed=seed,
                    plan_digest=pdigest,
                ), **common)
                fault_arm.append(_outcome("fault", b, fi, spec.fault_type, t, seed, fr))
                cr = fork(path, agent, intervention=Intervention.control(
                    k=k, trial_index=t, seed=seed
                ), **common)
                control_arm.append(_outcome("control", b, fi, spec.fault_type, t, seed, cr))
            trials += fault_arm + control_arm
            summary = summarize_cell(
                fault_arm, control_arm, resamples=plan.bootstrap_resamples,
                seed=trial_seed(plan.seed, k, fi, -1),
            )
            cells.append({"k": k, "tool": b.tool, "fault_index": fi,
                          "fault_type": spec.fault_type, "params": dict(spec.params),
                          "fork_at_seq": at, "summary": summary})
            if progress is not None:
                progress(f"k={k} {spec.fault_type}: done ({plan.trials} paired trials)")
    report = ExperimentReport(
        experiment_id=exp_id, plan=plan.to_json(), plan_digest=pdigest, source_run_id=run_id,
        source_root_hash=manifest["root_hash"], oracle=oname, cells=cells, trials=trials,
        skipped=skipped,
    )
    base = f"experiments/{exp_id}"
    bundle.write_bytes(f"{base}/plan.json", _dump(plan.to_json()))
    report.results_path = bundle.write_bytes(f"{base}/results.json", _dump(report.to_dict()))
    return report


def _dump(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()

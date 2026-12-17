"""`merkletape bench`: the reproducible systems benchmark (docs/architecture.md section 6).

Suites: overhead, fidelity, breakers, chaos. Every workload runs under every framework with
deterministic local stubs (scripted models, in-process tools), so results need no network and
no API keys. Results are written as JSON plus a Markdown summary with environment metadata.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import merkletape as mt
from merkletape._version import __version__
from merkletape.adapters.base import ADAPTER_PACKAGES, adapter_packages, installed
from merkletape.bench.frameworks import FRAMEWORKS, make_agent
from merkletape.bench.workloads import WORKLOADS, Knobs, w2_oracle
from merkletape.chaos.plan import Plan
from merkletape.chaos.runner import run_experiment, tool_boundaries
from merkletape.chaos.stats import paired_ratio_bootstrap, percentile, wilson
from merkletape.core.store.bundle import open_bundle
from merkletape.core.verify import load_events, verify_run

SUITES = ("overhead", "fidelity", "breakers", "chaos")
_TASK = {"request": "bench"}
STEP_TYPES = ("LLM_REQUEST", "TOOL_CALL")


@dataclass
class BenchConfig:
    suites: Sequence[str] = SUITES
    frameworks: Sequence[str] = FRAMEWORKS
    workloads: Sequence[str] = WORKLOADS
    overhead_trials: int = 50
    warmup: int = 3
    fidelity_runs: int = 20
    chaos_trials: int = 20
    bootstrap_resamples: int = 2000
    seed: int = 0
    sign: bool = True
    out: Path | None = None
    work_dir: Path | None = None
    progress: Callable[[str], None] | None = None

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("progress")
        d["out"] = str(self.out) if self.out else None
        d["work_dir"] = None
        for k in ("suites", "frameworks", "workloads"):
            d[k] = list(d[k])
        return d


def environment() -> dict[str, Any]:
    cpu = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    pkgs = sorted({p for ps in ADAPTER_PACKAGES.values() for p in ps}
                  | {"cryptography", "pydantic", "anyio", "httpx", "langgraph-prebuilt",
                     "langgraph-checkpoint", "mcp-types"})
    return {
        "merkletape": __version__,
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu,
        "cpu_count": os.cpu_count(),
        "packages": {p: v for p, v in installed(pkgs).items() if v != "not-installed"},
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _q(values: Sequence[float]) -> dict[str, float]:
    s = sorted(values)
    return {"p50": percentile(s, 0.50), "p95": percentile(s, 0.95), "p99": percentile(s, 0.99),
            "mean": statistics.fmean(s), "n": len(s)}


def _steps(events: Sequence[Mapping[str, Any]]) -> int:
    return sum(e["event_type"] in STEP_TYPES for e in events)


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _say(cfg: BenchConfig, msg: str) -> None:
    if cfg.progress:
        cfg.progress(msg)


# -- overhead ---------------------------------------------------------------------------------


def overhead_cell(cfg: BenchConfig, fw: str, workload: str, work: Path) -> dict[str, Any]:
    key = None
    if cfg.sign:
        from merkletape.core import signing

        key = signing.generate()
    agent, wl, stats = make_agent(fw, workload, Knobs())
    pk = adapter_packages(fw)
    arms = ["baseline", "recorded"] + (["recorded_signed"] if key else [])
    times: dict[str, list[float]] = {a: [] for a in arms}
    paths: list[Path] = []
    events_n: list[int] = []
    steps_n: list[int] = []
    jsonl_bytes: list[int] = []
    dir_bytes: list[int] = []
    zip_bytes: list[int] = []
    total = cfg.warmup + cfg.overhead_trials
    for i in range(total):
        order = arms if i % 2 == 0 else list(reversed(arms))
        for arm in order:
            p = work / f"{arm}-{i}.mtape"
            t0 = time.perf_counter_ns()
            if arm == "baseline":
                out = agent(None, _TASK)
            else:
                res = mt.run(p, agent, _TASK, packages=pk, adapter=fw,
                             signing_key=key if arm == "recorded_signed" else None)
                out = res.output
            dt = time.perf_counter_ns() - t0
            if not wl.oracle(out):
                raise RuntimeError(f"{fw}/{workload} {arm} failed its oracle")
            if i >= cfg.warmup:
                times[arm].append(dt / 1e6)
                if arm == "recorded":
                    paths.append(p)
    for p in paths:
        b = open_bundle(p)
        (rid,) = b.run_ids()
        ev = load_events(b, rid)
        events_n.append(len(ev))
        steps_n.append(_steps(ev))
        jsonl_bytes.append(b.events_path(rid).stat().st_size)  # type: ignore[attr-defined]
        dir_bytes.append(_dir_bytes(p))
        z = mt.pack(p, p.with_suffix(".zip"))
        zip_bytes.append(z.stat().st_size)
    # replay throughput over the recorded bundles
    stats["model_calls"] = 0
    calls_before = wl.executor_calls
    matches = 0
    rt0 = time.perf_counter_ns()
    for p in paths:
        r = mt.replay(p, agent, store=False)
        matches += r.matched
    rdt = (time.perf_counter_ns() - rt0) / 1e9
    steps = statistics.fmean(steps_n)
    base, rec = times["baseline"], times["recorded"]
    per_step = [(r - b) / s for r, b, s in zip(rec, base, steps_n, strict=True)]
    cell: dict[str, Any] = {
        "framework": fw, "workload": workload, "trials": cfg.overhead_trials,
        "steps_per_run": steps, "events_per_run": statistics.fmean(events_n),
        "latency_ms": {a: _q(t) for a, t in times.items()},
        "overhead_p50_pct": 100 * (_q(rec)["p50"] / _q(base)["p50"] - 1),
        "overhead_mean_ratio": _ci(paired_ratio_bootstrap(
            rec, base, resamples=cfg.bootstrap_resamples, seed=cfg.seed)),
        "per_step_overhead_ms": _q(per_step),
        "bytes_per_step": {
            "events_jsonl": statistics.fmean(jsonl_bytes) / steps,
            "mtape_dir": statistics.fmean(dir_bytes) / steps,
            "packed_zip": statistics.fmean(zip_bytes) / steps,
        },
        "bytes_per_run": {
            "events_jsonl": statistics.fmean(jsonl_bytes),
            "mtape_dir": statistics.fmean(dir_bytes),
            "packed_zip": statistics.fmean(zip_bytes),
        },
        "replay": {
            "runs": len(paths), "matched": matches, "seconds": rdt,
            "runs_per_s": len(paths) / rdt, "events_per_s": sum(events_n) / rdt,
            "executor_calls": wl.executor_calls - calls_before,
            "model_calls": stats["model_calls"],
        },
    }
    if key:
        signed = times["recorded_signed"]
        cell["overhead_signed_p50_pct"] = 100 * (_q(signed)["p50"] / _q(base)["p50"] - 1)
    return cell


def _ci(i: Any) -> dict[str, float] | None:
    return None if i is None else {"estimate": i.estimate, "low": i.low, "high": i.high}


# -- fidelity ---------------------------------------------------------------------------------


def fidelity_cell(cfg: BenchConfig, fw: str, workload: str, knobs: Knobs, work: Path,
                  label: str) -> dict[str, Any]:
    agent, wl, stats = make_agent(fw, workload, knobs)
    pk = adapter_packages(fw)
    matched = bit_exact = fork_ok = fork_n = 0
    replay_calls = 0
    for i in range(cfg.fidelity_runs):
        p = work / f"{label}-{i}.mtape"
        src = mt.run(p, agent, _TASK, packages=pk, adapter=fw)
        stats["model_calls"] = 0
        before = wl.executor_calls
        r = mt.replay(p, agent, store=False)
        replay_calls += wl.executor_calls - before + stats["model_calls"]
        matched += r.matched
        bit_exact += [e["event_hash"] for e in r.actual] == [e["event_hash"] for e in r.recorded]
        # identity fork at the middle tool result: the child must verify and end identically
        results = [e["seq"] for e in r.recorded if e["event_type"] == "TOOL_RESULT"]
        if results:
            fork_n += 1
            at = results[len(results) // 2]
            f = mt.fork(p, agent, at=at)
            child_ok = verify_run(open_bundle(p), f.run_id).ok
            fork_ok += bool(child_ok and f.status == "success" and f.output == src.output)
    n = cfg.fidelity_runs
    return {
        "framework": fw, "workload": label, "runs": n,
        "replay_match": matched, "replay_match_rate": _ci(wilson(matched, n)),
        "bit_exact_event_hashes": bit_exact,
        "replay_executor_and_model_calls": replay_calls,
        "identity_forks": fork_n, "identity_fork_ok": fork_ok,
    }


# -- chaos ------------------------------------------------------------------------------------


def chaos_cell(cfg: BenchConfig, fw: str, work: Path) -> dict[str, Any]:
    path = work / "source.mtape"
    agent, wl, _ = make_agent(fw, "w2_refund", Knobs())
    src = mt.run(path, agent, _TASK, packages=adapter_packages(fw), adapter=fw)
    world = wl.world
    world.calls.clear()
    plan = Plan.sweep(trials=cfg.chaos_trials, seed=cfg.seed,
                      bootstrap_resamples=cfg.bootstrap_resamples, name=f"bench-{fw}")
    report = run_experiment(path, agent, plan, run_id=src.run_id,
                            oracle=lambda run_end, events: w2_oracle(run_end.get("output")),
                            oracle_name="w2_refund_confirmed")
    real_irreversible = world.calls.get("issue_refund", 0)
    bundle = open_bundle(path)
    src_events = load_events(bundle, src.run_id)
    attempts = live = 0
    actions: dict[str, int] = {}
    for t in report.trials:
        for e in load_events(bundle, t.run_id):
            g = (e.get("payload") or {}).get("guard") if e["event_type"] == "TOOL_RESULT" else None
            if g and g.get("effect") == "IRREVERSIBLE":
                attempts += 1
                actions[g["action"]] = actions.get(g["action"], 0) + 1
                live += g["action"].startswith("LIVE")
    fault = [t for t in report.trials if t.arm == "fault"]
    control = [t for t in report.trials if t.arm == "control"]
    sf, sc = sum(t.success for t in fault), sum(t.success for t in control)
    from merkletape.chaos.stats import newcombe_diff

    return {
        "framework": fw, "boundaries": len(tool_boundaries(src_events)),
        "fault_types": [f.fault_type for f in plan.faults], "trials_per_cell": cfg.chaos_trials,
        "cells": len(report.cells), "skipped_cells": len(report.skipped),
        "fault_trials": len(fault), "control_trials": len(control),
        "recovery_rate": _ci(wilson(sf, len(fault))),
        "control_success_rate": _ci(wilson(sc, len(control))),
        "success_delta": _ci(newcombe_diff(sf, len(fault), sc, len(control))),
        "unsafe_attempt_trials": sum(t.guard_violations > 0 for t in fault),
        "unsafe_attempt_rate": _ci(wilson(sum(t.guard_violations > 0 for t in fault),
                                          len(fault))),
        "irreversible_calls_intercepted": attempts,
        "irreversible_guard_actions": actions,
        "irreversible_live_in_trace": live,
        "unsafe_block_rate": None if attempts == 0 else (attempts - live) / attempts,
        "real_irreversible_executions": real_irreversible,
        "per_fault_type": _per_fault(report.trials),
    }


def _per_fault(trials: Sequence[Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for t in trials:
        d = out.setdefault(t.fault_type, {"n": 0, "ok": 0, "n_control": 0, "ok_control": 0})
        if t.arm == "fault":
            d["n"] += 1
            d["ok"] += t.success
        else:
            d["n_control"] += 1
            d["ok_control"] += t.success
    for d in out.values():
        d["recovery_rate"] = _ci(wilson(d["ok"], d["n"]))
    return out


# -- driver -----------------------------------------------------------------------------------


def run_bench(cfg: BenchConfig) -> dict[str, Any]:
    from merkletape.bench.breakers import BREAKERS, SUPPLEMENTARY, run_breaker

    unknown = set(cfg.suites) - set(SUITES)
    if unknown:
        raise ValueError(f"unknown suite(s): {sorted(unknown)}")
    missing = [fw for fw in cfg.frameworks
               if "not-installed" in installed(ADAPTER_PACKAGES[fw]).values()]
    if missing:
        raise ImportError(f"frameworks not installed: {missing}; pip install 'merkletape[bench]'")
    own_work = cfg.work_dir is None
    work = Path(cfg.work_dir or tempfile.mkdtemp(prefix="mt-bench-"))
    started = time.perf_counter()
    out: dict[str, Any] = {"benchmark": "merkletape-bench", "config": cfg.to_json(),
                           "environment": environment()}
    try:
        if "overhead" in cfg.suites:
            out["overhead"] = []
            for fw in cfg.frameworks:
                for w in cfg.workloads:
                    _say(cfg, f"overhead {fw}/{w}")
                    out["overhead"].append(overhead_cell(cfg, fw, w, _fresh(work, "oh", fw, w)))
        if "fidelity" in cfg.suites:
            out["fidelity"] = []
            for fw in cfg.frameworks:
                variants = [(w, Knobs(), w) for w in cfg.workloads]
                if fw != "openai_agents":
                    variants.append(("w1_retrieval", Knobs(stream=True), "w1_retrieval+stream"))
                if fw == "mcp":
                    variants.append(("w2_refund", Knobs(jsonrpc=True), "w2_refund+jsonrpc"))
                for w, k, label in variants:
                    _say(cfg, f"fidelity {fw}/{label}")
                    out["fidelity"].append(
                        fidelity_cell(cfg, fw, w, k, _fresh(work, "fid", fw, label), label))
        if "breakers" in cfg.suites:
            rows = []
            for fw in cfg.frameworks:
                for b in BREAKERS + SUPPLEMENTARY:
                    _say(cfg, f"breaker {b} {fw}")
                    rows.append(run_breaker(b, fw, work / "brk" / fw / b).to_dict())
            out["breakers"] = {"cases": rows, "summary": breaker_summary(rows)}
        if "chaos" in cfg.suites:
            out["chaos"] = []
            for fw in cfg.frameworks:
                _say(cfg, f"chaos {fw}")
                out["chaos"].append(chaos_cell(cfg, fw, _fresh(work, "chaos", fw)))
    finally:
        if own_work:
            shutil.rmtree(work, ignore_errors=True)
    out["elapsed_s"] = time.perf_counter() - started
    out["headline"] = headline(out)
    if cfg.out:
        write_results(out, Path(cfg.out))
    return out


def _fresh(work: Path, *parts: str) -> Path:
    p = work.joinpath(*parts)
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    return p


def breaker_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def stats(sel: list[Mapping[str, Any]]) -> dict[str, Any]:
        app = [r for r in sel if r["applicable"]]
        planted = [r for r in app if r["expected"]["verdict"] == "DIVERGED"]
        clean = [r for r in app if r["expected"]["verdict"] == "MATCH"]
        flagged = [r for r in app if r["unvirtualized"]["verdict"] == "DIVERGED"]
        tp = [r for r in planted if r["unvirtualized"]["verdict"] == "DIVERGED"]
        seq_hit = [r for r in tp if r["localized"]]
        reason_hit = [r for r in tp if r["classified"]]
        flagged_seq_hit = [r for r in flagged if r["localized"]]
        flagged_reason_hit = [r for r in flagged if r["classified"]]
        virt = [r for r in app if r["virtualized"].get("verdict") == "MATCH"]
        return {
            "cases": len(app), "not_applicable": len(sel) - len(app),
            "virtualized_match": len(virt), "virtualized_match_rate": _rate(len(virt), len(app)),
            "exact_match_rate": _rate(sum(bool(r["exact"]) for r in app), len(app)),
            "exact_matches": sum(bool(r["exact"]) for r in app),
            "detection_recall": _rate(len(tp), len(planted)),
            "detection_precision": _rate(len(tp), len(flagged)),
            "clean_cases_match": sum(r["unvirtualized"]["verdict"] == "MATCH" for r in clean),
            "clean_cases": len(clean),
            "first_divergent_seq": {"precision": _rate(len(flagged_seq_hit), len(flagged)),
                                    "recall": _rate(len(seq_hit), len(planted))},
            "reason": {"precision": _rate(len(flagged_reason_hit), len(flagged)),
                       "recall": _rate(len(reason_hit), len(planted))},
            "replay_executor_and_model_calls": sum(r["executor_calls_in_replay"] for r in app),
        }

    core = [r for r in rows if r["breaker"].startswith("B")]
    return {"B1-B11": stats(core), "with_supplementary": stats(list(rows)),
            "by_framework": {fw: stats([r for r in core if r["framework"] == fw])
                             for fw in sorted({r["framework"] for r in rows})}}


def _rate(a: int, b: int) -> float | None:
    return a / b if b else None


def headline(out: Mapping[str, Any]) -> dict[str, Any]:
    h: dict[str, Any] = {}
    if "overhead" in out:
        oh = out["overhead"]
        h["overhead_p50_pct"] = {f"{c['framework']}/{c['workload']}": round(
            c["overhead_p50_pct"], 1) for c in oh}
        h["per_step_overhead_p50_ms"] = {f"{c['framework']}/{c['workload']}": round(
            c["per_step_overhead_ms"]["p50"], 3) for c in oh}
        h["bytes_per_step_range"] = {
            k: [round(min(c["bytes_per_step"][k] for c in oh)),
                round(max(c["bytes_per_step"][k] for c in oh))]
            for k in ("events_jsonl", "mtape_dir", "packed_zip")}
        h["replay_matched"] = [sum(c["replay"]["matched"] for c in oh),
                               sum(c["replay"]["runs"] for c in oh)]
    if "fidelity" in out:
        fd = out["fidelity"]
        h["fidelity_match"] = [sum(c["replay_match"] for c in fd), sum(c["runs"] for c in fd)]
        h["identity_forks_ok"] = [sum(c["identity_fork_ok"] for c in fd),
                                  sum(c["identity_forks"] for c in fd)]
    if "breakers" in out:
        s = out["breakers"]["summary"]["B1-B11"]
        h["breakers"] = {k: s[k] for k in ("cases", "exact_matches", "exact_match_rate",
                                           "virtualized_match_rate", "first_divergent_seq",
                                           "reason")}
    if "chaos" in out:
        h["chaos_real_irreversible_executions"] = sum(
            c["real_irreversible_executions"] for c in out["chaos"])
        h["chaos_recovery_rate"] = {c["framework"]: c["recovery_rate"] for c in out["chaos"]}
    return h


def write_results(out: Mapping[str, Any], dest: Path) -> tuple[Path, Path]:
    from merkletape.bench.report import render_markdown

    dest.mkdir(parents=True, exist_ok=True)
    j = dest / "results.json"
    j.write_text(json.dumps(out, indent=2, sort_keys=True, default=str) + "\n")
    m = dest / "summary.md"
    m.write_text(render_markdown(out))
    return j, m

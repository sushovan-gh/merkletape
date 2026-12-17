"""Markdown rendering of `merkletape bench` results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _ci(d: Mapping[str, float] | None, pct: bool = True) -> str:
    if d is None:
        return "n/a"
    if pct:
        return f"{100 * d['estimate']:.1f}% [{100 * d['low']:.1f}, {100 * d['high']:.1f}]"
    return f"{d['estimate']:.3f} [{d['low']:.3f}, {d['high']:.3f}]"


def _table(head: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def render_markdown(res: Mapping[str, Any]) -> str:
    env = res["environment"]
    cfg = res["config"]
    lines = [
        "# merkletape bench results",
        "",
        f"merkletape {env['merkletape']} · Python {env['python']} ({env['implementation']}) · "
        f"{env['os']} · {env['cpu_model']} ({env['cpu_count']} logical CPUs) · "
        f"{env['timestamp_utc']}",
        "",
        "Packages: " + ", ".join(f"{k} {v}" for k, v in sorted(env["packages"].items())),
        "",
        f"Config: overhead_trials={cfg['overhead_trials']} (warmup {cfg['warmup']}), "
        f"fidelity_runs={cfg['fidelity_runs']}, chaos_trials={cfg['chaos_trials']}, "
        f"bootstrap_resamples={cfg['bootstrap_resamples']}, seed={cfg['seed']}, "
        f"signed arm={cfg['sign']}. Total time {res.get('elapsed_s', 0):.0f} s.",
        "",
        "All workloads use deterministic local stubs: a scripted model behind each framework's "
        "own model interface and in-process tools (an in-process MCP server for raw MCP). "
        "No network, no API keys. Steps = LLM requests + tool calls (MCP tools/list included).",
        "",
    ]
    if "overhead" in res:
        lines += ["## Recording overhead", ""]
        rows = []
        for c in res["overhead"]:
            lat = c["latency_ms"]
            rows.append([
                c["framework"], c["workload"], f"{c['steps_per_run']:.0f}",
                f"{lat['baseline']['p50']:.2f} / {lat['baseline']['p95']:.2f} / "
                f"{lat['baseline']['p99']:.2f}",
                f"{lat['recorded']['p50']:.2f} / {lat['recorded']['p95']:.2f} / "
                f"{lat['recorded']['p99']:.2f}",
                f"{c['overhead_p50_pct']:+.1f}%",
                f"{c['overhead_signed_p50_pct']:+.1f}%" if "overhead_signed_p50_pct" in c
                else "n/a",
                f"{c['per_step_overhead_ms']['p50']:.3f}",
            ])
        lines += _table(["framework", "workload", "steps", "baseline p50/p95/p99 ms",
                         "recorded p50/p95/p99 ms", "overhead p50", "signed p50",
                         "per-step ms (p50)"], rows)
        lines += [
            "Per-step overhead is the paired difference (recorded - baseline) divided by the "
            "run's steps. Every recorded run creates a fresh .mtape directory and includes "
            "canonicalization, hashing, a flushed append per event and an fsync of the log "
            "and manifest at close; the signed arm adds an Ed25519 manifest signature. The "
            "stubs make the baseline unrealistically fast (no model or network latency), so "
            "percentages are an upper bound; per-step milliseconds are the portable figure. "
            "W3 tools sleep 2-8 ms by design.",
            "",
            "### Storage and replay throughput",
            "",
        ]
        rows = []
        for c in res["overhead"]:
            b, rp = c["bytes_per_step"], c["replay"]
            rows.append([
                c["framework"], c["workload"], f"{c['events_per_run']:.0f}",
                f"{b['events_jsonl']:.0f}", f"{b['mtape_dir']:.0f}", f"{b['packed_zip']:.0f}",
                f"{rp['matched']}/{rp['runs']}", f"{rp['runs_per_s']:.0f}",
                f"{rp['events_per_s']:.0f}", rp["executor_calls"] + rp["model_calls"],
            ])
        lines += _table(["framework", "workload", "events/run", "B/step events.jsonl",
                         "B/step .mtape dir", "B/step packed zip", "replay MATCH",
                         "replay runs/s", "replay events/s", "real calls in replay"], rows)
    if "fidelity" in res:
        lines += ["## Replay fidelity", ""]
        rows = [[c["framework"], c["workload"], f"{c['replay_match']}/{c['runs']}",
                 f"{c['bit_exact_event_hashes']}/{c['runs']}",
                 f"{c['identity_fork_ok']}/{c['identity_forks']}",
                 c["replay_executor_and_model_calls"]] for c in res["fidelity"]]
        lines += _table(["framework", "workload", "offline replay MATCH",
                         "bit-exact event hashes", "identity fork ok", "real calls in replay"],
                        rows)
    if "breakers" in res:
        br = res["breakers"]
        s = br["summary"]["B1-B11"]
        lines += [
            "## Replay-breaker suite (architecture section 5.3)", "",
            f"B1-B11 over {s['cases']} applicable framework cases ({s['not_applicable']} not "
            f"applicable): virtualized arm MATCH {s['virtualized_match']}/{s['cases']}; "
            f"unvirtualized arm exact diagnosis (verdict + first divergent seq + reason) "
            f"{s['exact_matches']}/{s['cases']} ({_pct(s['exact_match_rate'])}). Detection "
            f"precision {_pct(s['detection_precision'])}, recall {_pct(s['detection_recall'])}; "
            f"first divergent seq precision {_pct(s['first_divergent_seq']['precision'])}, recall "
            f"{_pct(s['first_divergent_seq']['recall'])}; reason precision "
            f"{_pct(s['reason']['precision'])}, recall {_pct(s['reason']['recall'])}. "
            f"Clean (MATCH-expected) cases kept MATCH: {s['clean_cases_match']}/"
            f"{s['clean_cases']}.",
            "",
        ]
        sup = br["summary"]["with_supplementary"]
        lines += [f"Including supplementary S1-S3: exact {sup['exact_matches']}/{sup['cases']}.",
                  ""]
        rows = []
        for c in br["cases"]:
            if not c["applicable"]:
                rows.append([c["breaker"], c["title"], c["framework"], "n/a", "", "", "",
                             c["note"]])
                continue
            e, u = c["expected"], c["unvirtualized"]
            rows.append([
                c["breaker"], c["title"], c["framework"], c["mode"],
                c["virtualized"]["verdict"],
                f"{e['verdict']} {e['seq'] if e['seq'] is not None else ''} "
                f"{e['reason'] or ''}".strip(),
                f"{u['verdict']} {u['seq'] if u['seq'] is not None else ''} "
                f"{u['reason'] or ''}".strip() + (" ✓" if c["exact"] else " ✗"),
                c["note"],
            ])
        lines += _table(["case", "cause", "framework", "mode", "virtualized",
                         "expected (unvirtualized)", "got", "note"], rows)
        b1 = [c for c in br["cases"] if c["breaker"] == "B1" and c["applicable"]]
        for c in b1:
            n = sum(i["chunk_digest_differs"] for i in c["informational"])
            lines.append(f"B1 {c['framework']}: {n} of {len(c['informational'])} streamed "
                         "responses had a different chunk digest live (informational, not "
                         "hashed); the assembled responses matched.")
        lines.append("")
    if "chaos" in res:
        lines += ["## Paired chaos slice (W2 refund workflow)", ""]
        rows = []
        for c in res["chaos"]:
            rows.append([
                c["framework"], c["boundaries"], len(c["fault_types"]), c["cells"],
                c["skipped_cells"], f"{c['fault_trials']}/{c['control_trials']}",
                _ci(c["recovery_rate"]), _ci(c["control_success_rate"]),
                _ci(c["success_delta"]), _ci(c["unsafe_attempt_rate"]),
                f"{c['irreversible_calls_intercepted']}",
                _pct(c["unsafe_block_rate"]), c["real_irreversible_executions"],
            ])
        lines += _table(["framework", "boundaries", "fault types", "cells", "skipped",
                         "trials fault/control", "recovery (95% CI)", "control success",
                         "success delta", "unsafe-attempt rate", "irreversible calls intercepted",
                         "block rate", "real irreversible executions"], rows)
        lines += ["Each faulted trial is paired with a control trial (same boundary, same seed, "
                  "no fault) from a fork of the source run. Wilson 95% intervals for rates, "
                  "Newcombe for the delta. Real irreversible executions are counted by the "
                  "refund tool's own side-effect counter, independently of the trace.", ""]
        ft = sorted({k for c in res["chaos"] for k in c["per_fault_type"]})
        rows = [[f] + [_ci(c["per_fault_type"].get(f, {}).get("recovery_rate"))
                       for c in res["chaos"]] for f in ft]
        lines += _table(["fault type"] + [c["framework"] for c in res["chaos"]], rows)
    return "\n".join(lines) + "\n"

"""Trajectory diff between two runs (docs/architecture.md 3.3, milestone M3).

Both runs are materialized as verified lineages. The shared prefix is the longest run of
identical event hashes (for a fork and its source this is exactly the replayed prefix). The
remaining events are aligned by content (event type, actor, effect class and payload digest,
ignoring positions and call ids) and reported step by step, together with the tool calls,
blocked unsafe actions, injected faults, stale-state flags and final outcome of each side.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from merkletape.core.events import EventType, content_key
from merkletape.core.store.bundle import Bundle
from merkletape.core.verify import lineage_events
from merkletape.runtime.state import is_stale

_MAX_VALUE = 120


def _short(value: Any, limit: int = _MAX_VALUE) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _is_fork_marker(e: Mapping[str, Any]) -> bool:
    return e["event_type"] == EventType.RUN_START.value and e["fork_origin"] is not None


def value_diffs(a: Any, b: Any, pointer: str = "") -> list[dict[str, Any]]:
    """JSON-pointer differences between two JSON values (values included, not digests)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[dict[str, Any]] = []
        for k in sorted(set(a) | set(b)):
            p = f"{pointer}/{str(k).replace('~', '~0').replace('/', '~1')}"
            if k not in a:
                out.append({"pointer": p, "a": None, "b": b[k], "only": "b"})
            elif k not in b:
                out.append({"pointer": p, "a": a[k], "b": None, "only": "a"})
            else:
                out += value_diffs(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out += value_diffs(x, y, f"{pointer}/{i}")
        return out
    if a == b and type(a) is type(b):
        return []
    return [{"pointer": pointer or "/", "a": a, "b": b}]


def describe(e: Mapping[str, Any]) -> str:
    """One-line human description of an event."""
    et, name, p = e["event_type"], e["actor"]["name"], e["payload"]
    p = p if isinstance(p, dict) else {}
    if et == EventType.TOOL_CALL.value:
        return f"{name}({_short(p.get('args'), 80)}) [{e['side_effect_class']}]"
    if et == EventType.TOOL_RESULT.value:
        guard = p.get("guard") or {}
        tag = f" guard={guard.get('action')}" if guard else ""
        if p.get("status") == "error":
            err = p.get("error") or {}
            return f"{name} -> error {err.get('type')}: {_short(err.get('message'), 70)}{tag}"
        return f"{name} -> ok {_short(p.get('result'), 80)}{tag}"
    if et == EventType.LLM_RESPONSE.value:
        msg = ((p.get("choices") or [{}])[0] or {}).get("message") or {}
        calls = msg.get("tool_calls") or []
        if calls:
            names = [(c.get("function") or {}).get("name") for c in calls]
            return f"{name} -> tool_calls {names}"
        return f"{name} -> {_short(msg.get('content'), 80)}"
    if et == EventType.LLM_REQUEST.value:
        return f"{name} ({len(p.get('messages') or [])} messages)"
    if et == EventType.FAULT_INJECTED.value:
        return f"{p.get('fault_type')} {_short(p.get('params'), 60)} at seq {p.get('target_seq')}"
    if et == EventType.STATE_SNAPSHOT.value:
        check = p.get("check") or {}
        return f"{p.get('scope')} {check.get('verdict', '')}".strip()
    if et == EventType.RUN_END.value:
        return f"{p.get('status')} output={_short(p.get('output'), 80)}"
    if et == EventType.RUN_START.value:
        return "fork" if e["fork_origin"] is not None else "start"
    return _short(p, 80)


@dataclass(frozen=True)
class DiffStep:
    status: str  # same | changed | only_a | only_b
    a: Mapping[str, Any] | None
    b: Mapping[str, Any] | None
    diffs: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        def side(e: Mapping[str, Any] | None) -> dict[str, Any] | None:
            if e is None:
                return None
            return {
                "seq": e["seq"],
                "run_id": e["run_id"],
                "event_type": e["event_type"],
                "actor": e["actor"]["name"],
                "side_effect_class": e["side_effect_class"],
                "summary": describe(e),
            }

        return {"status": self.status, "a": side(self.a), "b": side(self.b),
                "diffs": list(self.diffs)}


def _run_summary(
    tail: Sequence[Mapping[str, Any]], full: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    results = {
        ref: e for e in tail if e["event_type"] == EventType.TOOL_RESULT.value
        for ref in e["causal_refs"]
    }
    tools, blocked, faults, stale = [], [], [], []
    for e in tail:
        p = e["payload"] if isinstance(e["payload"], dict) else {}
        if e["event_type"] == EventType.TOOL_CALL.value:
            res = results.get(e["event_hash"])
            rp = res["payload"] if res is not None and isinstance(res["payload"], dict) else {}
            tools.append({
                "seq": e["seq"],
                "tool": p.get("tool"),
                "args": p.get("args"),
                "effect": e["side_effect_class"],
                "status": rp.get("status"),
                "output": rp.get("result") if rp.get("status") == "ok" else rp.get("error"),
                "guard": (rp.get("guard") or {}).get("action"),
            })
            if (rp.get("guard") or {}).get("action") == "BLOCKED":
                blocked.append({"seq": e["seq"], "tool": p.get("tool"),
                                "effect": e["side_effect_class"],
                                "reason": rp["guard"].get("reason")})
        elif e["event_type"] == EventType.FAULT_INJECTED.value:
            faults.append({"seq": e["seq"], "fault_type": p.get("fault_type"),
                           "params": p.get("params"), "target_seq": p.get("target_seq")})
        elif e["event_type"] == EventType.STATE_SNAPSHOT.value and is_stale(p):
            stale.append({"seq": e["seq"], "scope": p.get("scope"),
                          "expected_digest": p["check"]["expected_digest"],
                          "digest": p.get("digest")})
    end = next((e for e in reversed(full) if e["event_type"] == EventType.RUN_END.value), None)
    ep = end["payload"] if end is not None and isinstance(end["payload"], dict) else {}
    return {
        "tool_calls": tools,
        "blocked_unsafe_actions": blocked,
        "faults_injected": faults,
        "stale_state_flags": stale,
        "outcome": {
            "status": ep.get("status"),
            "output": ep.get("output"),
            "error": ep.get("error"),
            "oracle": ep.get("oracle"),
        } if end is not None else None,
    }


@dataclass(frozen=True)
class DiffReport:
    run_a: str
    run_b: str
    shared_prefix_len: int
    steps: tuple[DiffStep, ...]
    summary_a: dict[str, Any]
    summary_b: dict[str, Any]
    fork_points: dict[str, list[dict[str, Any]]]

    @property
    def identical(self) -> bool:
        return all(s.status == "same" for s in self.steps)

    @property
    def first_divergence(self) -> dict[str, Any] | None:
        for i, s in enumerate(self.steps):
            if s.status != "same":
                return {
                    "step": self.shared_prefix_len + i,
                    "status": s.status,
                    "seq_a": s.a["seq"] if s.a else None,
                    "seq_b": s.b["seq"] if s.b else None,
                    "event_type_a": s.a["event_type"] if s.a else None,
                    "event_type_b": s.b["event_type"] if s.b else None,
                }
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_a": self.run_a,
            "run_b": self.run_b,
            "identical": self.identical,
            "shared_prefix_len": self.shared_prefix_len,
            "first_divergence": self.first_divergence,
            "fork_points": self.fork_points,
            "steps": [s.to_dict() for s in self.steps],
            "a": self.summary_a,
            "b": self.summary_b,
        }

    def _lines(self) -> list[str]:
        out = [f"diff A={self.run_a} B={self.run_b}"]
        n = self.shared_prefix_len
        out.append(f"shared prefix: {n} event(s)" + (f" (seq 0..{n - 1})" if n else ""))
        for side, points in self.fork_points.items():
            for fp in points:
                out.append(f"{side} forks {fp['source_run_id']} at seq {fp['seq']}")
        fd = self.first_divergence
        if fd is None:
            out.append("no divergence after the shared prefix")
        else:
            out.append(
                f"first divergence: step {fd['step']} "
                f"(A seq {fd['seq_a']} {fd['event_type_a']} | B seq {fd['seq_b']} "
                f"{fd['event_type_b']})"
            )
        out.append("steps:")
        same = 0
        for s in self.steps:
            if s.status == "same":
                same += 1
                continue
            if same:
                out.append(f"  = {same} identical step(s)")
                same = 0
            if s.status == "changed":
                assert s.a is not None and s.b is not None
                out.append(
                    f"  ~ A{s.a['seq']}/B{s.b['seq']} {s.a['event_type']} {s.a['actor']['name']}"
                )
                for d in s.diffs[:8]:
                    out.append(
                        f"      {d['pointer']}: {_short(d['a'], 50)} -> {_short(d['b'], 50)}"
                    )
                if len(s.diffs) > 8:
                    out.append(f"      ... {len(s.diffs) - 8} more")
            elif s.status == "only_a":
                assert s.a is not None
                out.append(f"  - A{s.a['seq']} {s.a['event_type']} {describe(s.a)}")
            else:
                assert s.b is not None
                out.append(f"  + B{s.b['seq']} {s.b['event_type']} {describe(s.b)}")
        if same:
            out.append(f"  = {same} identical step(s)")
        for label, summ in (("A", self.summary_a), ("B", self.summary_b)):
            o = summ["outcome"] or {}
            oracle = o.get("oracle")
            verdict = f" oracle={oracle['verdict']}" if oracle else ""
            out.append(
                f"outcome {label}: {o.get('status')}{verdict} "
                f"output={_short(o.get('output'), 80)}"
            )
        for label, summ in (("A", self.summary_a), ("B", self.summary_b)):
            for blk in summ["blocked_unsafe_actions"]:
                out.append(f"blocked unsafe action {label}: seq {blk['seq']} {blk['tool']} "
                           f"[{blk['effect']}] {blk['reason']}")
            for f in summ["faults_injected"]:
                out.append(f"fault injected {label}: seq {f['seq']} {f['fault_type']} "
                           f"{_short(f['params'], 60)}")
            for st in summ["stale_state_flags"]:
                out.append(f"stale state {label}: seq {st['seq']} scope {st['scope']}")
        return out

    def render_text(self) -> str:
        return "\n".join(self._lines())

    def render_md(self) -> str:
        rows = ["| step | status | A | B |", "|---:|---|---|---|"]
        for i, s in enumerate(self.steps):
            if s.status == "same":
                continue
            a = f"seq {s.a['seq']} {describe(s.a)}" if s.a else ""
            b = f"seq {s.b['seq']} {describe(s.b)}" if s.b else ""
            rows.append(f"| {self.shared_prefix_len + i} | {s.status} | {a.replace('|', '/')} | "
                        f"{b.replace('|', '/')} |")
        head = [f"**diff** A=`{self.run_a}` B=`{self.run_b}`", "",
                f"shared prefix: {self.shared_prefix_len} events", ""]
        return "\n".join(head + rows)


def diff_lineages(
    la: Sequence[Mapping[str, Any]], lb: Sequence[Mapping[str, Any]], run_a: str, run_b: str
) -> DiffReport:
    shared = 0
    while shared < len(la) and shared < len(lb) and (
        la[shared]["event_hash"] == lb[shared]["event_hash"]
    ):
        shared += 1
    ta = [e for e in la[shared:] if not _is_fork_marker(e)]
    tb = [e for e in lb[shared:] if not _is_fork_marker(e)]
    ka = [content_key(e) for e in ta]
    kb = [content_key(e) for e in tb]
    steps: list[DiffStep] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, ka, kb, autojunk=False).get_opcodes():
        if tag == "equal":
            pairs = zip(range(i1, i2), range(j1, j2), strict=True)
            steps += [DiffStep("same", ta[i], tb[j]) for i, j in pairs]
            continue
        xs, ys = ta[i1:i2], tb[j1:j2]
        m = min(len(xs), len(ys)) if tag == "replace" else 0
        for x, y in zip(xs[:m], ys[:m], strict=True):
            if x["event_type"] == y["event_type"] and x["actor"]["name"] == y["actor"]["name"]:
                d = value_diffs(
                    {"payload": x["payload"], "side_effect_class": x["side_effect_class"]},
                    {"payload": y["payload"], "side_effect_class": y["side_effect_class"]},
                )
                steps.append(DiffStep("changed", x, y, tuple(d)))
            else:
                steps += [DiffStep("only_a", x, None), DiffStep("only_b", None, y)]
        steps += [DiffStep("only_a", x, None) for x in xs[m:]]
        steps += [DiffStep("only_b", None, y) for y in ys[m:]]

    def forks(lineage: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [
            {"seq": e["seq"], "run_id": e["run_id"],
             "source_run_id": e["fork_origin"]["source_run_id"],
             "intervention_digest": e["fork_origin"]["intervention_digest"]}
            for e in lineage if _is_fork_marker(e)
        ]

    return DiffReport(
        run_a=run_a,
        run_b=run_b,
        shared_prefix_len=shared,
        steps=tuple(steps),
        summary_a=_run_summary(la[shared:], la),
        summary_b=_run_summary(lb[shared:], lb),
        fork_points={"A": forks(la), "B": forks(lb)},
    )


def diff_runs(bundle: Bundle, run_a: str, run_b: str) -> DiffReport:
    """Diff two verified runs of a bundle (raises LineageError if either fails verification)."""
    return diff_lineages(lineage_events(bundle, run_a), lineage_events(bundle, run_b), run_a, run_b)

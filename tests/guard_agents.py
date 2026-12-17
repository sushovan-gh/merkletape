"""Agents with one tool per effect class, driven by an explicit call schedule (guard tests)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import merkletape as mt
from merkletape import Effect, StateObservation

TOOLS = ("read", "idem", "rev", "irr", "unk")


@dataclass
class SWorld:
    calls: Counter[str] = field(default_factory=Counter)
    compensated: list[Any] = field(default_factory=list)
    version: int = 1


def make_schedule_agent(
    world: SWorld, schedule: Sequence[tuple[str, int]]
) -> Callable[[mt.Session, Any], Any]:
    def probe(a: Mapping[str, Any]) -> StateObservation:
        return StateObservation("store", version_token=world.version)

    def agent(rt: mt.Session, task_input: Any) -> Any:
        @rt.tool(effect=Effect.READ_ONLY, state_probe=probe)
        def read(x: int) -> int:
            world.calls["read"] += 1
            return x * 10

        @rt.tool(effect=Effect.IDEMPOTENT, idempotency_key=lambda a: f"k{a['x']}")
        def idem(x: int) -> int:
            world.calls["idem"] += 1
            return x + 100

        @rt.tool(effect=Effect.REVERSIBLE,
                 compensator=lambda a, r: world.compensated.append((a["x"], r)))
        def rev(x: int) -> int:
            world.calls["rev"] += 1
            return x + 200

        @rt.tool(effect=Effect.IRREVERSIBLE)
        def irr(x: int) -> int:
            world.calls["irr"] += 1
            return x + 300

        @rt.tool  # no declared effect class: must be treated as IRREVERSIBLE
        def unk(x: int) -> int:
            world.calls["unk"] += 1
            return x + 400

        fns = {"read": read, "idem": idem, "rev": rev, "irr": irr, "unk": unk}
        out = []
        for name, x in schedule:
            try:
                out.append(fns[name](x=x))
            except Exception as exc:  # GuardViolation and recorded errors are part of the run
                out.append(f"{type(exc).__name__}")
        return out

    return agent

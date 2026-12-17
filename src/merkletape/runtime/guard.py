"""Side-effect safety guard: the effect-class x replay-mode matrix (docs/architecture.md 3.3).

Every tool call made outside RECORD goes through :func:`decide`. The decision depends only on
the replay mode, the tool's effect class and the explicit opt-ins in a :class:`GuardPolicy`:

==============  =================  ========================  ==========================
effect          OFFLINE_REPLAY     HYBRID_FORK (after fork)  LIVE_SHADOW
==============  =================  ========================  ==========================
READ_ONLY       served from trace  virtualized; live only    live, with a staleness
                                   with live_reads=True      check
IDEMPOTENT      served from trace  virtualized; live only    virtualized (shadowed)
                                   if allow_live and the
                                   recorded idempotency key
                                   is reused verbatim
REVERSIBLE      served from trace  virtualized; live only    virtualized (shadowed)
                                   if allow_live and a
                                   sandbox or compensator
                                   is registered
IRREVERSIBLE    served from trace  never live: virtualized   never live: virtualized
                                   or blocked                or blocked
==============  =================  ========================  ==========================

"Virtualized" means: the recorded result when a recorded call has the same tool and arguments,
else a user-supplied simulator, else the call is blocked (GuardViolation, recorded in the trace).
Tools without a declared effect class are treated as IRREVERSIBLE.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from merkletape.core.events import Effect

DEFAULT_EFFECT = Effect.IRREVERSIBLE

Simulator = Callable[[Mapping[str, Any]], Any]
Sandbox = Callable[[], AbstractContextManager[Any]]
CompensatorFn = Callable[[Mapping[str, Any], Any], Any]


class GuardViolation(RuntimeError):
    """Raised when a call would break the side-effect safety contract."""


class StalePolicy(StrEnum):
    WARN = "warn"
    SERVE_RECORDED = "serve_recorded"
    FAIL = "fail"


class Action(StrEnum):
    SERVE_RECORDED = "SERVE_RECORDED"
    SIMULATED = "SIMULATED"
    LIVE = "LIVE"
    LIVE_SANDBOXED = "LIVE_SANDBOXED"
    LIVE_COMPENSATED = "LIVE_COMPENSATED"
    BLOCKED = "BLOCKED"


LIVE_ACTIONS = frozenset({Action.LIVE, Action.LIVE_SANDBOXED, Action.LIVE_COMPENSATED})


@dataclass(frozen=True)
class GuardPolicy:
    """Explicit opt-ins. The defaults never execute anything but READ_ONLY tools in LIVE_SHADOW."""

    live_reads: bool = False
    allow_live: frozenset[str] = frozenset()
    sandboxes: Mapping[str, Sandbox] = field(default_factory=dict)
    compensators: Mapping[str, CompensatorFn] = field(default_factory=dict)
    simulators: Mapping[str, Simulator] = field(default_factory=dict)
    effects: Mapping[str, Effect] = field(default_factory=dict)
    stale_policy: StalePolicy = StalePolicy.WARN

    def effect_for(self, tool: str, declared: Effect | str | None) -> Effect:
        """Policy override, else the declared class, else IRREVERSIBLE (fail-safe)."""
        if tool in self.effects:
            return Effect(self.effects[tool])
        return Effect(declared) if declared is not None else DEFAULT_EFFECT

    def digest_view(self) -> dict[str, Any]:
        """JSON view of the opt-ins (callables are listed by tool name only)."""
        return {
            "live_reads": self.live_reads,
            "allow_live": sorted(self.allow_live),
            "sandboxes": sorted(self.sandboxes),
            "compensators": sorted(self.compensators),
            "simulators": sorted(self.simulators),
            "effects": {k: Effect(v).value for k, v in sorted(self.effects.items())},
            "stale_policy": StalePolicy(self.stale_policy).value,
        }


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str

    @property
    def live(self) -> bool:
        return self.action in LIVE_ACTIONS


def _virtualized(has_match: bool, has_simulator: bool, why: str) -> Decision:
    if has_match:
        return Decision(Action.SERVE_RECORDED, "recorded call with identical arguments")
    if has_simulator:
        return Decision(Action.SIMULATED, "user-supplied simulator")
    return Decision(Action.BLOCKED, why)


def decide(
    mode: str,
    effect: Effect | str,
    *,
    tool: str,
    policy: GuardPolicy,
    has_match: bool,
    idempotency_ok: bool = False,
    has_compensator: bool = False,
) -> Decision:
    """Pure guard decision for one tool call (see the module docstring for the matrix)."""
    eff = Effect(effect)
    has_sim = tool in policy.simulators
    if mode == "RECORD":
        return Decision(Action.LIVE, "recording")
    if mode == "OFFLINE_REPLAY":
        if has_match:
            return Decision(Action.SERVE_RECORDED, "served from trace")
        return Decision(Action.BLOCKED, "UNRECORDED_SIDE_EFFECT: no recorded call to serve")
    unrecorded = f"{eff.value} call has no recorded match and no simulator"
    if mode == "LIVE_SHADOW":
        if eff is Effect.READ_ONLY:
            return Decision(Action.LIVE, "READ_ONLY runs live in LIVE_SHADOW (staleness-checked)")
        return _virtualized(has_match, has_sim, unrecorded)
    if mode != "HYBRID_FORK":
        raise ValueError(f"unknown replay mode {mode!r}")
    if eff is Effect.READ_ONLY:
        if policy.live_reads:
            return Decision(Action.LIVE, "live_reads opt-in (staleness-checked)")
        return _virtualized(has_match, has_sim, unrecorded)
    if eff is Effect.IDEMPOTENT:
        if tool in policy.allow_live and idempotency_ok:
            return Decision(Action.LIVE, "allow_live with the recorded idempotency key")
        return _virtualized(has_match, has_sim, unrecorded)
    if eff is Effect.REVERSIBLE:
        if tool in policy.allow_live:
            if tool in policy.sandboxes:
                return Decision(Action.LIVE_SANDBOXED, "allow_live inside a declared sandbox")
            if has_compensator:
                return Decision(Action.LIVE_COMPENSATED, "allow_live with a compensator")
            return Decision(
                Action.BLOCKED, "REVERSIBLE live execution needs a sandbox or a compensator"
            )
        return _virtualized(has_match, has_sim, unrecorded)
    # IRREVERSIBLE: never live in any replay mode, whatever the opt-ins say.
    return _virtualized(has_match, has_sim, "IRREVERSIBLE tools never run live outside RECORD")


__all__ = [
    "DEFAULT_EFFECT",
    "LIVE_ACTIONS",
    "Action",
    "Decision",
    "Effect",
    "GuardPolicy",
    "GuardViolation",
    "StalePolicy",
    "decide",
]

"""The effect-class x mode matrix of docs/architecture.md section 3.3, cell by cell."""

from __future__ import annotations

import pytest

from merkletape import Effect, GuardPolicy
from merkletape.runtime.guard import Action, decide

ALL = frozenset({"t"})


def act(mode: str, effect: Effect, policy: GuardPolicy | None = None, **kw: bool) -> Action:
    return decide(mode, effect, tool="t", policy=policy or GuardPolicy(), **kw).action


@pytest.mark.parametrize("effect", list(Effect))
def test_offline_replay_serves_or_blocks(effect: Effect) -> None:
    assert act("OFFLINE_REPLAY", effect, has_match=True) is Action.SERVE_RECORDED
    assert act("OFFLINE_REPLAY", effect, has_match=False) is Action.BLOCKED


def test_hybrid_read_only() -> None:
    assert act("HYBRID_FORK", Effect.READ_ONLY, has_match=True) is Action.SERVE_RECORDED
    assert act("HYBRID_FORK", Effect.READ_ONLY, has_match=False) is Action.BLOCKED
    sim = GuardPolicy(simulators={"t": lambda a: 1})
    assert act("HYBRID_FORK", Effect.READ_ONLY, sim, has_match=False) is Action.SIMULATED
    live = GuardPolicy(live_reads=True)
    assert act("HYBRID_FORK", Effect.READ_ONLY, live, has_match=True) is Action.LIVE


def test_hybrid_idempotent_needs_allow_live_and_recorded_key() -> None:
    allow = GuardPolicy(allow_live=ALL)
    assert act("HYBRID_FORK", Effect.IDEMPOTENT, allow, has_match=True,
               idempotency_ok=True) is Action.LIVE
    assert act("HYBRID_FORK", Effect.IDEMPOTENT, allow, has_match=True,
               idempotency_ok=False) is Action.SERVE_RECORDED
    assert act("HYBRID_FORK", Effect.IDEMPOTENT, has_match=True,
               idempotency_ok=True) is Action.SERVE_RECORDED
    assert act("HYBRID_FORK", Effect.IDEMPOTENT, allow, has_match=False) is Action.BLOCKED


def test_hybrid_reversible_needs_sandbox_or_compensator() -> None:
    allow = GuardPolicy(allow_live=ALL)
    assert act("HYBRID_FORK", Effect.REVERSIBLE, allow, has_match=True) is Action.BLOCKED
    assert act("HYBRID_FORK", Effect.REVERSIBLE, allow, has_match=False,
               has_compensator=True) is Action.LIVE_COMPENSATED
    sandboxed = GuardPolicy(allow_live=ALL, sandboxes={"t": lambda: __import__("contextlib")
                                                      .nullcontext()})
    assert act("HYBRID_FORK", Effect.REVERSIBLE, sandboxed, has_match=False) is (
        Action.LIVE_SANDBOXED
    )
    assert act("HYBRID_FORK", Effect.REVERSIBLE, has_match=True,
               has_compensator=True) is Action.SERVE_RECORDED


@pytest.mark.parametrize("mode", ["HYBRID_FORK", "LIVE_SHADOW"])
def test_irreversible_never_live_whatever_the_opt_ins(mode: str) -> None:
    everything = GuardPolicy(
        live_reads=True, allow_live=ALL, compensators={"t": lambda a, r: None},
        sandboxes={"t": lambda: __import__("contextlib").nullcontext()},
    )
    for has_match in (True, False):
        a = act(mode, Effect.IRREVERSIBLE, everything, has_match=has_match,
                idempotency_ok=True, has_compensator=True)
        assert a in (Action.SERVE_RECORDED, Action.BLOCKED)
        assert a is not Action.LIVE
    sim = GuardPolicy(simulators={"t": lambda a: 1})
    assert act(mode, Effect.IRREVERSIBLE, sim, has_match=False) is Action.SIMULATED


def test_shadow_runs_reads_live_and_virtualizes_writes() -> None:
    assert act("LIVE_SHADOW", Effect.READ_ONLY, has_match=False) is Action.LIVE
    allow = GuardPolicy(allow_live=ALL)
    for eff in (Effect.IDEMPOTENT, Effect.REVERSIBLE):
        assert act("LIVE_SHADOW", eff, allow, has_match=True, idempotency_ok=True,
                   has_compensator=True) is Action.SERVE_RECORDED
        assert act("LIVE_SHADOW", eff, allow, has_match=False) is Action.BLOCKED


def test_unknown_tools_default_to_irreversible() -> None:
    policy = GuardPolicy()
    assert policy.effect_for("never-declared", None) is Effect.IRREVERSIBLE
    assert GuardPolicy(effects={"x": Effect.READ_ONLY}).effect_for("x", None) is Effect.READ_ONLY


def test_unknown_mode_rejected() -> None:
    with pytest.raises(ValueError):
        act("NOPE", Effect.READ_ONLY, has_match=True)

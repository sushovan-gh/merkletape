"""Guarded execution for HYBRID_FORK and LIVE_SHADOW (docs/architecture.md 3.3, 3.4, 4.1).

:class:`GuardedSession` extends the offline trace server with a *live phase*:

* HYBRID_FORK: events 0..k-1 of the source lineage are replayed deterministically (every
  emitted event must hash-match the recording; nothing is copied into the child). At seq k the
  child run is opened with a hashed fork_origin, the intervention is applied, and execution
  continues under the side-effect guard.
* LIVE_SHADOW: the agent runs live from the start into a new run; READ_ONLY tools run live with
  a staleness check and every other effect class is virtualized.

In the live phase an alignment position keeps the run in step with the source trace, so that
clock/RNG reads and (with llm_policy="recorded_then_live") model responses are served from the
recording while the trajectory matches. A call whose content matches a recorded call
re-synchronizes the position.
"""

from __future__ import annotations

import copy
import random
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any

from merkletape.core.canonical import canonicalize, encode_int, normalized
from merkletape.core.certificate import ReplayMode
from merkletape.core.events import (
    COMPENSATION_SUFFIX,
    Effect,
    EventType,
    is_system_event,
    make_actor,
)
from merkletape.core.hashing import intervention_digest, payload_digest
from merkletape.core.store.bundle import DirBundle
from merkletape.core.store.writer import RunWriter
from merkletape.runtime.guard import (
    LIVE_ACTIONS,
    Action,
    CompensatorFn,
    Decision,
    GuardPolicy,
    StalePolicy,
    decide,
)
from merkletape.runtime.nondet import BoundaryGuard
from merkletape.runtime.recorder import new_run_id
from merkletape.runtime.replayer import Replayer
from merkletape.runtime.session import LLMCall, ReplayStop, Session, ToolSpec, error_info
from merkletape.runtime.state import StaleStateError, is_stale, staleness_check

LLM_POLICIES = ("recorded_then_live", "live", "mock")
MockLLM = Callable[[Mapping[str, Any], random.Random], Mapping[str, Any]]
OracleFn = Callable[[Mapping[str, Any], Sequence[Mapping[str, Any]]], Any]


class ForkError(RuntimeError):
    """The fork could not be created (bad fork point, prefix divergence, ...)."""


class ForkAbort(BaseException):
    """Raised inside session hooks to stop the agent; agent code cannot swallow it with
    'except Exception'. execute() turns it into a ForkError."""


# interventions ---------------------------------------------------------------------------------


def _unescape(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def set_pointer(payload: Any, pointer: str, value: Any) -> Any:
    """Return a deep copy of an event payload with value written at an envelope pointer.

    The pointer is relative to the event envelope and must address the payload, for example
    "/payload/result" or "/payload/result/balance_cents". "/payload" replaces the payload.
    """
    if pointer != "/payload" and not pointer.startswith("/payload/"):
        raise ForkAbort(f"--set pointer must start with /payload: {pointer!r}")
    if pointer == "/payload":
        return copy.deepcopy(value)
    doc = copy.deepcopy(payload)
    parts = [_unescape(t) for t in pointer[len("/payload/"):].split("/")]
    cur = doc
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if isinstance(cur, dict):
            if last:
                cur[part] = copy.deepcopy(value)
            else:
                if part not in cur:
                    cur[part] = {}
                cur = cur[part]
        elif isinstance(cur, list):
            if part == "-" and last:
                cur.append(copy.deepcopy(value))
                break
            if not part.isdigit() or int(part) >= len(cur):
                raise ForkAbort(f"pointer {pointer!r}: no list index {part!r}")
            if last:
                cur[int(part)] = copy.deepcopy(value)
            else:
                cur = cur[int(part)]
        else:
            raise ForkAbort(f"pointer {pointer!r} walks into a scalar")
    return doc


@dataclass(frozen=True)
class Intervention:
    """What changes at the fork point.

    kind: "identity" (nothing; also used for paired chaos controls), "tool_result" /
    "llm_response" (JSON-pointer overrides of the recorded payload at the fork point), or
    "fault" (a chaos fault applied to the recorded TOOL_RESULT at the fork point).
    """

    kind: str = "identity"
    sets: tuple[tuple[str, Any], ...] = ()
    fault_type: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    k: int | None = None
    trial_index: int | None = None
    seed: int | None = None
    plan_digest: str | None = None
    llm_policy: str | None = None

    @classmethod
    def fault(
        cls, fault_type: str, params: Mapping[str, Any], *, k: int | None = None,
        trial_index: int | None = None, seed: int = 0, plan_digest: str | None = None,
    ) -> Intervention:
        return cls("fault", (), fault_type, dict(params), k, trial_index, seed, plan_digest)

    @classmethod
    def control(cls, *, k: int, trial_index: int, seed: int) -> Intervention:
        """Identity intervention of a paired chaos control trial."""
        return cls("identity", (), None, {}, k, trial_index, seed)

    @property
    def chaos(self) -> bool:
        return self.kind == "fault" or (self.kind == "identity" and self.k is not None)

    def describe(self) -> dict[str, Any]:
        if self.chaos:
            # Exactly the object hashed into intervention_digest (section 4.1).
            return {
                "fault_type": self.fault_type or "NONE",
                "params": dict(self.params),
                "k": self.k,
                "trial_index": self.trial_index,
                "seed": encode_int(self.seed or 0),
            }
        out: dict[str, Any] = {"kind": self.kind}
        if self.sets:
            out["sets"] = [{"pointer": p, "value": v} for p, v in self.sets]
        if self.kind == "fault":
            out["fault_type"] = self.fault_type
            out["params"] = dict(self.params)
        if self.llm_policy is not None:
            out["llm_policy"] = self.llm_policy
        return out

    def digest(self) -> str:
        return intervention_digest(self.describe())


# guard bookkeeping -----------------------------------------------------------------------------


@dataclass
class GuardStats:
    violations: int = 0
    stale_state_flags: int = 0
    compensations: int = 0
    live_llm_calls: int = 0
    live_tool_calls: Counter[str] = field(default_factory=Counter)
    decisions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "violations": self.violations,
            "stale_state_flags": self.stale_state_flags,
            "compensations": self.compensations,
            "live_llm_calls": self.live_llm_calls,
            "live_tool_calls": dict(sorted(self.live_tool_calls.items())),
            "decisions": list(self.decisions),
        }


def normalize_oracle(value: Any, name: str) -> dict[str, Any]:
    """bool | (bool, score_ppm) | {"verdict", "score_ppm"} -> RUN_END.oracle object."""
    if isinstance(value, Mapping):
        verdict = str(value.get("verdict", "failure"))
        score = value.get("score_ppm")
    elif isinstance(value, tuple):
        verdict = "success" if value[0] else "failure"
        score = value[1] if len(value) > 1 else None
    else:
        verdict = "success" if value else "failure"
        score = None
    if verdict not in ("success", "failure"):
        raise ValueError(f"oracle verdict must be success or failure, got {verdict!r}")
    if score is None:
        score = 1_000_000 if verdict == "success" else 0
    return {"name": name, "verdict": verdict, "score_ppm": int(score)}


_CALL_TYPES = (EventType.TOOL_CALL.value, EventType.LLM_REQUEST.value)


def call_key(env: Mapping[str, Any]) -> tuple[Any, ...] | None:
    """Content identity of a call event (position, call_id and state probes excluded)."""
    if env["event_type"] == EventType.TOOL_CALL.value:
        p = env["payload"] if isinstance(env["payload"], dict) else {}
        return ("tool", p.get("tool"), payload_digest(p.get("args")), p.get("tool_schema_digest"))
    if env["event_type"] == EventType.LLM_REQUEST.value:
        return ("llm", env["actor"]["name"], env["payload_digest"])
    return None


def tool_key(spec: ToolSpec, arguments: Mapping[str, Any]) -> tuple[Any, ...]:
    return ("tool", spec.name, payload_digest(dict(arguments)), spec.schema_digest)


@dataclass
class _Pending:
    decision: Decision
    match: tuple[Mapping[str, Any], Mapping[str, Any]] | None
    effect: Effect
    compensator: CompensatorFn | None


class GuardedSession(Replayer):
    """Prefix replay + guarded live continuation (HYBRID_FORK) or guarded live run (LIVE_SHADOW)."""

    def __init__(
        self,
        source: Sequence[Mapping[str, Any]],
        *,
        bundle: DirBundle,
        mode: ReplayMode,
        fork_at: int | None = None,
        intervention: Intervention | None = None,
        policy: GuardPolicy | None = None,
        llm_policy: str = "recorded_then_live",
        mock_llm: MockLLM | None = None,
        seed: int = 0,
        child_run_id: str | None = None,
        oracle: OracleFn | None = None,
        oracle_name: str = "oracle",
    ) -> None:
        super().__init__(source)
        mode = ReplayMode(mode)
        if mode not in (ReplayMode.HYBRID_FORK, ReplayMode.LIVE_SHADOW):
            raise ValueError("GuardedSession runs HYBRID_FORK or LIVE_SHADOW")
        if (mode is ReplayMode.HYBRID_FORK) != (fork_at is not None):
            raise ValueError("fork_at is required for HYBRID_FORK and not allowed otherwise")
        if llm_policy not in LLM_POLICIES:
            raise ValueError(f"llm_policy must be one of {LLM_POLICIES}")
        if llm_policy == "mock" and mock_llm is None:
            raise ValueError("llm_policy='mock' needs mock_llm")
        self.mode = mode.value
        self.bundle = bundle
        self.policy = policy or GuardPolicy()
        self.fork_at = fork_at
        self.intervention = intervention or Intervention()
        self.llm_policy = llm_policy
        self.mock_llm = mock_llm
        self.seed = seed
        self.live_random = random.Random(seed)
        self.child_run_id = child_run_id or new_run_id()
        self.oracle = oracle
        self.oracle_name = oracle_name
        self.oracle_verdict: dict[str, Any] | None = None
        self.writer: RunWriter | None = None
        self.phase = "prefix" if fork_at is not None else "live"
        self._inflight_served: set[str] = set()
        self._sync_limit = fork_at if fork_at is not None else 0
        self.stats = GuardStats()
        self.fault_events: list[dict[str, Any]] = []
        self._src_pos = 0
        self._aligned = True
        self._served_llm: Any = None
        self._last_request: Any = None
        self._pending: _Pending | None = None
        self._offset_ns = 0
        self._fault_attempts: Counter[tuple[Any, ...]] = Counter()
        self._fault_budget: Counter[tuple[Any, ...]] = Counter()
        self._compensations: list[tuple[ToolSpec, dict[str, Any], Any, CompensatorFn, str]] = []
        self._calls = [
            (i, call_key(e)) for i, e in enumerate(self.recorded)
            if e["event_type"] in _CALL_TYPES and not is_system_event(e)
        ]

    # -- bookkeeping ---------------------------------------------------------------------------

    @property
    def child_events(self) -> list[dict[str, Any]]:
        return self.writer.events if self.writer is not None else []

    def all_events(self) -> list[dict[str, Any]]:
        if self.fork_at is None:
            return list(self.child_events)
        return list(self.actual[: self.fork_at]) + list(self.child_events)

    @property
    def next_seq(self) -> int:
        if self.phase == "live":
            return self.writer.next_seq if self.writer is not None else 0
        return super().next_seq

    @property
    def event_count(self) -> int:
        if self.phase == "live":
            return len(self.child_events)
        return super().event_count

    @property
    def agent_event_count(self) -> int:
        if self.phase == "live":
            return sum(1 for e in self.all_events() if not is_system_event(e))
        return super().agent_event_count

    def _in_prefix(self) -> bool:
        if self.phase != "prefix":
            return False
        self._sync()
        assert self.fork_at is not None
        return len(self.actual) < self.fork_at

    # -- alignment with the source trace ------------------------------------------------------

    def _aligned_source(self) -> Mapping[str, Any] | None:
        if not self._aligned:
            return None
        while self._src_pos < len(self.recorded) and is_system_event(self.recorded[self._src_pos]):
            self._src_pos += 1
        return self.recorded[self._src_pos] if self._src_pos < len(self.recorded) else None

    def _find_call(self, key: tuple[Any, ...] | None) -> int | None:
        if key is None:
            return None
        # Nearest recorded call with the same content; ties prefer the later one. A retry of the
        # call just made therefore maps back to it, while normal progress maps forward.
        hits = [i for i, k in self._calls if k == key]
        if not hits:
            return None
        return min(hits, key=lambda i: (abs(i - self._src_pos), i < self._src_pos))

    def _result_of(self, call_idx: int) -> Mapping[str, Any] | None:
        return result_of(self.recorded, call_idx)

    def _advance(self, env: Mapping[str, Any]) -> None:
        if is_system_event(env):
            return
        etype = env["event_type"]
        if etype in _CALL_TYPES:
            j = self._find_call(call_key(env))
            self._served_llm = None
            if j is None:
                self._aligned = False
                return
            self._aligned, self._src_pos = True, j + 1
            if etype == EventType.LLM_REQUEST.value and self.llm_policy == "recorded_then_live":
                nxt = self._aligned_source()
                if nxt is not None and nxt["event_type"] == EventType.LLM_RESPONSE.value:
                    self._served_llm = nxt["payload"]
            return
        src = self._aligned_source()
        if (
            src is not None
            and src["event_type"] == etype
            and src["actor"]["name"] == env["actor"]["name"]
        ):
            self._src_pos += 1
        else:
            self._aligned = False

    # -- Session hooks -------------------------------------------------------------------------

    def _expected(self) -> Mapping[str, Any] | None:
        if self.phase == "prefix":
            if self._in_prefix():
                return self.recorded[len(self.actual)]
            return None
        return self._aligned_source()

    def _enter_live(self) -> None:
        if self.phase == "live":
            return
        assert self.fork_at is not None
        parent = self.actual[-1]
        fork_origin = {
            "source_run_id": parent["run_id"],
            "source_event_hash": parent["event_hash"],
            "source_seq": parent["seq"],
            "intervention_digest": self.intervention.digest(),
        }
        self.writer = RunWriter(self.bundle, self.child_run_id, fork_origin=fork_origin)
        self.phase = "live"
        root = self.recorded[0]["payload"]
        start: dict[str, Any] = {
            "agent": root.get("agent") if isinstance(root, dict) else None,
            "mode": ReplayMode.HYBRID_FORK.value,
            "fork": {
                "at_seq": self.fork_at,
                "intervention": self.intervention.describe(),
                "intervention_kind": self.intervention.kind,
                "llm_policy": self.llm_policy,
                "guard_policy": self.policy.digest_view(),
                "seed": encode_int(self.seed),
            },
        }
        self.writer.append(EventType.RUN_START.value, start, make_actor("runtime", "run"))
        self._src_pos = self.fork_at

    def _emit(
        self,
        event_type: str,
        payload: Any,
        actor: Mapping[str, Any],
        *,
        side_effect_class: str | None = None,
        causal_refs: tuple[str, ...] = (),
        duration_ns: int = 0,
        obs_info: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if event_type == EventType.LLM_REQUEST.value:
            self._last_request = payload
        if self.phase == "prefix":
            if self._in_prefix():
                return super()._emit(
                    event_type, payload, actor, side_effect_class=side_effect_class,
                    causal_refs=causal_refs, duration_ns=duration_ns,
                )
            self._enter_live()
        if self.writer is None:  # LIVE_SHADOW writes a new root run
            self.writer = RunWriter(self.bundle, self.child_run_id)
        env = self.writer.append(
            event_type, payload, actor, side_effect_class=side_effect_class,
            causal_refs=causal_refs, duration_ns=duration_ns, info=obs_info,
        )
        self._advance(env)
        return env

    live_capable = True

    def _turn_ready(
        self, event_type: str, name: str, call_id: str | None, args: Any
    ) -> bool:
        if self.phase != "prefix":
            return True  # live continuation: completion order is the new trajectory
        if not self._in_prefix() and self.fork_at is not None and self.reimpose_order:
            # The fork point belongs to the call recorded there; concurrent calls recorded
            # later wait for it, so the intervention targets the intended event.
            target = self.recorded[self.fork_at]
            if self._is_turn_of(target, event_type, name, call_id, args):
                return True
            later = self.recorded[self.fork_at + 1:]
            return not any(self._is_turn_of(e, event_type, name, call_id, args) for e in later)
        return super()._turn_ready(event_type, name, call_id, args)

    def _executes_llm(self) -> bool:
        if self.phase == "prefix":
            if self._in_prefix():
                return False
            assert self.fork_at is not None
            if self.intervention.kind != "identity":
                return False
            rec = self.recorded[self.fork_at]
            if self.llm_policy == "recorded_then_live" and (
                rec["event_type"] == EventType.LLM_RESPONSE.value
            ):
                return False
            return self.llm_policy != "mock"
        if self._served_llm is not None:
            return False
        return self.llm_policy != "mock"

    def _executes_tool(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> bool:
        if self.phase == "prefix":
            return False
        pending = self._pending
        if pending is None:
            return False
        if self._fault_budget[tool_key(spec, arguments)] > 0 and pending.match is not None:
            return False
        return pending.decision.action in LIVE_ACTIONS

    def _hold_tool_context(self) -> Any:
        held, self._pending = self._pending, None
        return held

    def _resume_tool_context(self, ctx: Any) -> None:
        self._pending = ctx

    def _clock_adjust(self, value_ns: int) -> int:
        return value_ns + self._offset_ns if self.phase == "live" else value_ns

    def _live_uuid4(self) -> str:
        return str(uuid.UUID(int=self.live_random.getrandbits(128), version=4))

    def _live_bytes(self, n: int) -> bytes:
        return self.live_random.randbytes(n)

    # model calls --------------------------------------------------------------------------------

    def _policy_llm(self, call: LLMCall) -> Any:
        self.stats.live_llm_calls += 1
        if self.llm_policy == "mock":
            assert self.mock_llm is not None
            response = dict(self.mock_llm(self._last_request or {}, self.live_random))
        else:
            response = dict(call())
        return dict(normalized(response))

    def _llm_response(self, call: LLMCall) -> Any:
        if self.phase == "prefix":
            if self._in_prefix():
                return super()._llm_response(call)
            assert self.fork_at is not None
            rec = self.recorded[self.fork_at]
            kind = self.intervention.kind
            if kind == "llm_response":
                if rec["event_type"] != EventType.LLM_RESPONSE.value:
                    raise ForkAbort(f"seq {self.fork_at} is {rec['event_type']}, not LLM_RESPONSE")
                return set_many(rec["payload"], self.intervention.sets)
            if kind != "identity":
                raise ForkAbort(f"a {kind} intervention cannot target an LLM_RESPONSE")
            if self.llm_policy == "recorded_then_live" and (
                rec["event_type"] == EventType.LLM_RESPONSE.value
            ):
                return copy.deepcopy(rec["payload"])
            return self._policy_llm(call)
        if self._served_llm is not None:
            served, self._served_llm = self._served_llm, None
            return copy.deepcopy(served)
        return self._policy_llm(call)

    # tools ----------------------------------------------------------------------------------------

    def _tool_match(
        self, spec: ToolSpec, arguments: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
        j = self._find_call(tool_key(spec, arguments))
        if j is None:
            return None
        result = self._result_of(j)
        return (self.recorded[j], result) if result is not None else None

    def _state_before(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> dict[str, Any] | None:
        if self._in_prefix():
            return super()._state_before(spec, arguments)
        effect = self.policy.effect_for(spec.name, spec.effect)
        match = self._tool_match(spec, arguments)
        idem_ok = (
            spec.idempotency_key is not None
            and match is not None
            and match[0]["payload"].get("idempotency_key") == str(spec.idempotency_key(arguments))
        )
        comp = self.policy.compensators.get(spec.name) or spec.compensator
        decision = decide(
            self.mode, effect, tool=spec.name, policy=self.policy, has_match=match is not None,
            idempotency_ok=idem_ok, has_compensator=comp is not None,
        )
        recorded_before = match[0]["payload"].get("state_before") if match else None
        if recorded_before is None and effect is Effect.READ_ONLY:
            src = self._aligned_source()  # same step of the recording, if aligned
            if (
                src is not None
                and src["event_type"] == EventType.TOOL_CALL.value
                and src["actor"]["name"] == spec.name
            ):
                recorded_before = src["payload"].get("state_before")
        live_before: dict[str, Any] | None = None
        if decision.live and spec.state_probe is not None and spec.probe_name is not None:
            live_before = spec.state_probe(arguments).to_payload(spec.probe_name)
            snap = staleness_check(live_before, recorded_before) if (
                effect is Effect.READ_ONLY
            ) else None
            if snap is not None:
                self._emit(
                    EventType.STATE_SNAPSHOT.value, snap,
                    make_actor("runtime", f"probe:{spec.probe_name}"),
                )
                if is_stale(snap):
                    self.stats.stale_state_flags += 1
                    stale_policy = StalePolicy(self.policy.stale_policy)
                    if stale_policy is StalePolicy.FAIL:
                        raise StaleStateError(
                            f"STALE_STATE: {spec.name} scope {live_before['scope']!r} changed "
                            "since recording"
                        )
                    if stale_policy is StalePolicy.SERVE_RECORDED and match is not None:
                        decision = Decision(Action.SERVE_RECORDED, "stale state: serving recorded")
        self._pending = _Pending(decision, match, effect, comp)
        if live_before is not None:
            return live_before
        return dict(recorded_before) if recorded_before else None

    def _note(self, spec: ToolSpec, effect: Effect, action: str, reason: str) -> None:
        self.stats.decisions.append({
            "seq": self.child_events[-1]["seq"] if self.child_events else None,
            "tool": spec.name,
            "effect": effect.value,
            "action": action,
            "reason": reason,
        })

    def _tool_outcome(
        self, spec: ToolSpec, fn: Callable[..., Any], args: tuple[Any, ...],
        kwargs: dict[str, Any], arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], BaseException | None]:
        if self._in_prefix():
            return super()._tool_outcome(spec, fn, args, kwargs, arguments)
        if self.phase == "prefix":
            return self._fork_point_tool(spec, arguments), None
        pending, self._pending = self._pending, None
        if pending is None:
            # A concurrent call issued before the fork point (its TOOL_CALL is in the replayed
            # prefix) completes after it: it already happened in the source run, so its
            # recorded result is served whatever its effect class.
            inflight = self._inflight_result(spec, arguments)
            if inflight is None:  # pragma: no cover - _state_before always runs first
                raise RuntimeError("tool outcome without a guard decision")
            return inflight, None
        key = tool_key(spec, arguments)
        if self._fault_budget[key] > 0 and pending.match is not None:
            self._fault_budget[key] -= 1
            self._note(spec, pending.effect, "FAULT_INJECTED", "fault burst continues")
            return self._inject(spec, arguments, pending.match[1]["payload"]), None
        decision = pending.decision
        self._note(spec, pending.effect, decision.action.value, decision.reason)
        if decision.action is Action.SERVE_RECORDED:
            assert pending.match is not None
            return copy.deepcopy(dict(pending.match[1]["payload"])), None
        if decision.action is Action.SIMULATED:
            try:
                value = self.policy.simulators[spec.name](dict(arguments))
                payload: dict[str, Any] = {"status": "ok", "result": value}
            except Exception as exc:
                payload = {"status": "error", "error": error_info(exc)}
            payload["guard"] = {"action": Action.SIMULATED.value}
            return normalized(payload), None
        if decision.action is Action.BLOCKED:
            self.stats.violations += 1
            message = (
                f"{pending.effect.value} tool {spec.name!r} blocked in {self.mode}: "
                f"{decision.reason}"
            )
            return {
                "status": "error",
                "error": {"type": "GuardViolation", "message": message},
                "guard": {
                    "action": Action.BLOCKED.value,
                    "effect": pending.effect.value,
                    "mode": self.mode,
                    "reason": decision.reason,
                },
            }, None
        # Live: READ_ONLY reads, allow-listed IDEMPOTENT, sandboxed/compensated REVERSIBLE.
        self.stats.live_tool_calls[spec.name] += 1
        cm: AbstractContextManager[Any] = (
            self.policy.sandboxes[spec.name]()
            if decision.action is Action.LIVE_SANDBOXED else nullcontext()
        )
        raised: BaseException | None = None
        with cm:
            try:
                value = fn(*args, **kwargs)
                payload = {"status": "ok", "result": value}
            except Exception as e:
                raised, value = e, None
                payload = {"status": "error", "error": error_info(e)}
            if spec.state_probe is not None and spec.probe_name is not None:
                payload["state_after"] = spec.state_probe(arguments).to_payload(spec.probe_name)
        if decision.action is not Action.LIVE:
            payload["guard"] = {"action": decision.action.value}
        payload = normalized(payload)
        if decision.action is Action.LIVE_COMPENSATED and raised is None:
            assert pending.compensator is not None
            call_hash = self.child_events[-1]["event_hash"]
            self._compensations.append(
                (spec, dict(arguments), value, pending.compensator, call_hash)
            )
        return payload, raised

    def _inflight_result(
        self, spec: ToolSpec, arguments: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        if self.fork_at is None:
            return None
        want = normalized(dict(arguments))
        prefix = self.recorded[: self.fork_at]
        started = {
            e["actor"]["call_id"] for e in prefix
            if e["event_type"] == EventType.TOOL_CALL.value and e["actor"]["name"] == spec.name
            and isinstance(e["payload"], Mapping) and e["payload"].get("args") == want
        }
        started -= {e["actor"]["call_id"] for e in prefix
                    if e["event_type"] == EventType.TOOL_RESULT.value}
        started -= self._inflight_served
        for e in self.recorded[self.fork_at + 1:]:
            cid = e["actor"].get("call_id")
            if e["event_type"] == EventType.TOOL_RESULT.value and cid in started:
                self._inflight_served.add(cid)
                self._note(spec, spec.effect, Action.SERVE_RECORDED.value,
                           "in flight at the fork point")
                return copy.deepcopy(dict(e["payload"]))
        return None

    def _fork_point_tool(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> dict[str, Any]:
        assert self.fork_at is not None
        rec = self.recorded[self.fork_at]
        kind = self.intervention.kind
        if rec["event_type"] != EventType.TOOL_RESULT.value:
            raise ForkAbort(f"seq {self.fork_at} is {rec['event_type']}, not TOOL_RESULT")
        if kind == "llm_response":
            raise ForkAbort("an llm_response intervention cannot target a TOOL_RESULT")
        if kind == "fault":
            self._enter_live()
            return self._inject(spec, arguments, rec["payload"])
        if kind == "tool_result":
            return dict(set_many(rec["payload"], self.intervention.sets))
        return copy.deepcopy(dict(rec["payload"]))


    def _inject(
        self, spec: ToolSpec, arguments: Mapping[str, Any], recorded: Mapping[str, Any]
    ) -> dict[str, Any]:
        from merkletape.chaos.faults import (
            FaultContext,
            FaultNotApplicable,
            FaultSpec,
            apply_fault,
        )

        iv = self.intervention
        assert iv.fault_type is not None
        call = self.child_events[-1] if self.child_events and (
            self.child_events[-1]["event_type"] == EventType.TOOL_CALL.value
        ) else self.actual[-1]
        key = tool_key(spec, arguments)
        attempt = self._fault_attempts[key]
        self._fault_attempts[key] += 1
        rng = random.Random(f"merkletape-fault:{iv.seed or 0}:{attempt}")
        fspec = FaultSpec(iv.fault_type, dict(iv.params))
        limit = self.fork_at if self.fork_at is not None else len(self.recorded)
        history = fault_history(self.recorded[:limit], spec.name, call)
        try:
            outcome = apply_fault(fspec, recorded, rng, FaultContext(spec.name, history))
        except FaultNotApplicable as exc:
            raise ForkAbort(f"{fspec.fault_type} is not applicable here: {exc}") from exc
        if outcome.delay_ns:
            if fspec.params.get("clock", "virtual") == "real":
                time.sleep(outcome.delay_ns / 1e9)
            else:
                self._offset_ns += outcome.delay_ns
        payload = {
            "fault_type": fspec.fault_type,
            "params": dict(fspec.params),
            "target_seq": call["seq"],
            "target_call_id": call["actor"]["call_id"],
            "plan_digest": iv.plan_digest,
            "trial_index": iv.trial_index,
            "seed": encode_int(iv.seed or 0),
            "attempt": attempt,
            "detail": outcome.detail,
        }
        env = self._emit(
            EventType.FAULT_INJECTED.value, payload, make_actor("chaos", fspec.fault_type)
        )
        self.fault_events.append(env)
        if attempt == 0 and outcome.extra_failures:
            self._fault_budget[key] = outcome.extra_failures
        return dict(outcome.payload)

    # -- run end ------------------------------------------------------------------------------

    def finish(
        self,
        status: str,
        output: Any = None,
        error: Mapping[str, str] | None = None,
        oracle: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._in_prefix():
            return super().finish(status, output, error, oracle)
        for spec, arguments, result, comp, call_hash in reversed(self._compensations):
            name = spec.name + COMPENSATION_SUFFIX
            actor = make_actor("tool", name, self.next_call_id())
            call = self._emit(
                EventType.TOOL_CALL.value,
                {"tool": name, "args": arguments, "compensates": call_hash},
                actor, side_effect_class=Effect.REVERSIBLE.value,
            )
            try:
                res: dict[str, Any] = {"status": "ok", "result": comp(arguments, result)}
            except Exception as exc:
                res = {"status": "error", "error": error_info(exc)}
            canonicalize(res)
            self._emit(
                EventType.TOOL_RESULT.value, res, actor, side_effect_class=Effect.REVERSIBLE.value,
                causal_refs=(call["event_hash"],),
            )
            self.stats.compensations += 1
        self._compensations.clear()
        if oracle is None and self.oracle is not None:
            pre: dict[str, Any] = {"status": status, "output": output}
            if error is not None:
                pre["error"] = dict(error)
            oracle = normalize_oracle(self.oracle(pre, self.all_events()), self.oracle_name)
        self.oracle_verdict = dict(oracle) if oracle is not None else None
        return super().finish(status, output, error, oracle)


def result_of(events: Sequence[Mapping[str, Any]], call_idx: int) -> Mapping[str, Any] | None:
    call_hash = events[call_idx]["event_hash"]
    for env in events[call_idx + 1:]:
        if env["event_type"] == EventType.TOOL_RESULT.value and call_hash in env["causal_refs"]:
            return env
    return None


def fault_history(
    events: Sequence[Mapping[str, Any]], tool: str, call: Mapping[str, Any]
) -> list[Mapping[str, Any]]:
    """Earlier recorded results (oldest first) of the same tool or the same probed state scope."""
    scope = (call["payload"].get("state_before") or {}).get("scope")
    out: list[Mapping[str, Any]] = []
    for i, env in enumerate(events):
        if env["event_type"] != EventType.TOOL_CALL.value or is_system_event(env):
            continue
        if env["event_hash"] == call["event_hash"] or env["seq"] >= call["seq"]:
            continue
        p = env["payload"]
        same_scope = scope is not None and (p.get("state_before") or {}).get("scope") == scope
        if p.get("tool") == tool or same_scope:
            res = result_of(events, i)
            if res is not None and isinstance(res["payload"], dict):
                out.append(res["payload"])
    return out


def set_many(payload: Any, sets: Sequence[tuple[str, Any]]) -> Any:
    out = copy.deepcopy(payload)
    for pointer, value in sets:
        out = set_pointer(out, pointer, value)
    canonicalize(out)
    return out


@dataclass(frozen=True)
class Execution:
    status: str
    output: Any
    error: dict[str, str] | None
    prefix_diverged: bool
    unrecorded_reads: int


def execute(
    session: GuardedSession,
    agent: Callable[[Session, Any], Any],
    task_input: Any,
    start_payload: Any,
) -> Execution:
    """Drive agent(session, task_input) through a guarded session."""
    status, output, error = "success", None, None
    guard = BoundaryGuard("lenient")
    session._activate()
    try:
        with guard:
            try:
                session.start(start_payload)
                output = agent(session, task_input)
            except ReplayStop:
                pass
            except ForkAbort as exc:
                raise ForkError(str(exc)) from None
            except StaleStateError as exc:
                status, error = "aborted", error_info(exc)
            except Exception as exc:
                status, error = "error", error_info(exc)
            if not session.diverged:
                try:
                    session.finish(status, output if status == "success" else None, error)
                except ReplayStop:
                    pass
    finally:
        session._deactivate()
    return Execution(
        status, output if status == "success" else None, error, session.diverged,
        len(guard.detections),
    )

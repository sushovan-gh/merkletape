"""Boundary API shared by the recorder and the offline replayer."""

from __future__ import annotations

import functools
import inspect
import random
from collections.abc import Callable, Mapping
from contextvars import Token
from dataclasses import dataclass
from typing import Any, TypeVar, overload

from merkletape.core import _clock
from merkletape.core.canonical import decode_int, encode_int, tag_bytes, untag_bytes
from merkletape.core.events import Effect, EventType, make_actor
from merkletape.core.hashing import payload_digest
from merkletape.runtime import nondet
from merkletape.runtime.guard import DEFAULT_EFFECT, GuardViolation
from merkletape.runtime.state import StateObservation

F = TypeVar("F", bound=Callable[..., Any])

StateProbe = Callable[[Mapping[str, Any]], StateObservation]
LLMCall = Callable[[], Mapping[str, Any]]
IdempotencyKey = Callable[[Mapping[str, Any]], str]
Compensator = Callable[[Mapping[str, Any], Any], Any]


class ReplayStop(BaseException):
    """Stops the agent at the first divergence (BaseException so agent code cannot swallow it
    with a plain 'except Exception')."""


class NotReplayableError(RuntimeError):
    """The recording lacks what replay needs (for example a redacted payload)."""


class RecordedToolError(Exception):
    """A tool error served from the trace during replay. str() equals the recorded message."""

    def __init__(
        self, error_type: str, message: str, info: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        #: The full recorded error object (for example http_status or retry_after_s).
        self.info: dict[str, Any] = dict(info or {"type": error_type, "message": message})


#: Builtin exception types mirrored on replay so that 'except ValueError' keeps working.
_MIRRORED = (
    ArithmeticError, AttributeError, IndexError, LookupError, NotImplementedError,
    RuntimeError, TypeError, ValueError, ZeroDivisionError, TimeoutError, ConnectionError,
)
#: Library exception types mirrored by name (checked before the builtin list).
_MIRRORED_LIBRARY: dict[str, type[BaseException]] = {"GuardViolation": GuardViolation}
_MIRROR_CACHE: dict[str, type[RecordedToolError]] = {}


def recorded_exception(
    error_type: str, message: str, info: Mapping[str, Any] | None = None
) -> RecordedToolError:
    """Rebuild a recorded tool error, as a subclass of the builtin type when it is safe."""
    base: type[BaseException] | None = _MIRRORED_LIBRARY.get(error_type) or next(
        (b for b in _MIRRORED if b.__name__ == error_type), None
    )
    if base is None:
        return RecordedToolError(error_type, message, info)
    cls = _MIRROR_CACHE.get(error_type)
    if cls is None:
        cls = type(error_type, (RecordedToolError, base), {})
        _MIRROR_CACHE[error_type] = cls
    return cls(error_type, message, info)


def error_info(exc: BaseException) -> dict[str, str]:
    if isinstance(exc, RecordedToolError):
        return {"type": exc.error_type, "message": exc.message}
    return {"type": type(exc).__name__, "message": str(exc)}


def _annotation(a: Any) -> str:
    if a is inspect.Parameter.empty:
        return ""
    if isinstance(a, str):
        return a
    return str(getattr(a, "__qualname__", repr(a)))


def tool_schema(fn: Callable[..., Any], name: str, schema: Mapping[str, Any] | None) -> Any:
    """The schema whose digest is recorded as tool_schema_digest (explicit, else the signature)."""
    if schema is not None:
        return dict(schema)
    sig = inspect.signature(fn)
    return {
        "name": name,
        "parameters": [
            {
                "name": p.name,
                "kind": p.kind.name,
                "annotation": _annotation(p.annotation),
                "has_default": p.default is not inspect.Parameter.empty,
            }
            for p in sig.parameters.values()
        ],
        "returns": _annotation(sig.return_annotation),
    }


@dataclass(frozen=True)
class ToolSpec:
    name: str
    effect: Effect
    schema_digest: str
    signature: inspect.Signature
    state_probe: StateProbe | None = None
    idempotency_key: IdempotencyKey | None = None
    compensator: Compensator | None = None

    @property
    def probe_name(self) -> str | None:
        if self.state_probe is None:
            return None
        return str(getattr(self.state_probe, "__name__", "probe"))


def run_start_payload(
    *,
    agent_name: str,
    entrypoint: str | None,
    task_input: Any,
    config: Any = None,
    adapter: str = "core",
) -> dict[str, Any]:
    agent: dict[str, Any] = {"name": agent_name}
    if entrypoint is not None:
        agent["entrypoint"] = entrypoint
    return {
        "agent": agent,
        "config_digest": payload_digest(config if config is not None else {}),
        "task_input": task_input,
        "adapter": adapter,
        "mode": "RECORD",
    }


class Session:
    """Common boundary logic. Subclasses decide how events are committed and values obtained."""

    mode = "RECORD"

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.tools: dict[str, ToolSpec] = {}
        self.llm_calls = 0
        self.tool_calls = 0
        self.normalizers: dict[str, Any] = {}
        self.warnings: list[str] = []
        self._call_counter = 0
        self._session_token: Token[Session | None] | None = None
        #: Source of fresh random values when nothing is served from a trace.
        self.live_random: random.Random = nondet._real_random

    # -- hooks implemented by Recorder / Replayer -------------------------------------------

    @property
    def next_seq(self) -> int:
        raise NotImplementedError

    @property
    def event_count(self) -> int:
        raise NotImplementedError

    def _emit(
        self,
        event_type: str,
        payload: Any,
        actor: Mapping[str, Any],
        *,
        side_effect_class: str | None = None,
        causal_refs: tuple[str, ...] = (),
        duration_ns: int = 0,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def _expected(self) -> Mapping[str, Any] | None:
        """The next recorded event (replay), or None (record)."""
        return None

    def _llm_response(self, call: LLMCall) -> Any:
        raise NotImplementedError

    def _tool_outcome(
        self, spec: ToolSpec, fn: Callable[..., Any], args: tuple[Any, ...],
        kwargs: dict[str, Any], arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], BaseException | None]:
        raise NotImplementedError

    def _state_before(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> dict[str, Any] | None:
        raise NotImplementedError

    @property
    def agent_event_count(self) -> int:
        """Agent-driven events so far across the whole lineage (runtime-emitted events such as a
        fork's RUN_START, FAULT_INJECTED or staleness checks are excluded), so that identical
        trajectories end with identical RUN_END payloads."""
        return self.event_count

    def _clock_adjust(self, value_ns: int) -> int:
        return value_ns

    def _live_uuid4(self) -> str:
        return str(nondet.real_uuid4())

    def _live_bytes(self, n: int) -> bytes:
        return nondet.os.urandom(n)

    # -- activation -------------------------------------------------------------------------

    def _activate(self) -> None:
        self._session_token = nondet._ACTIVE_SESSION.set(self)

    def _deactivate(self) -> None:
        if self._session_token is not None:
            nondet._ACTIVE_SESSION.reset(self._session_token)
            self._session_token = None

    # -- run boundaries ---------------------------------------------------------------------

    def start(self, payload: Any) -> dict[str, Any]:
        return self._emit(EventType.RUN_START.value, payload, make_actor("runtime", "run"))

    def finish(
        self,
        status: str,
        output: Any = None,
        error: Mapping[str, str] | None = None,
        oracle: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": status,
            "output": output,
            "counts": {
                "events": self.agent_event_count + 1,
                "llm_calls": self.llm_calls,
                "tool_calls": self.tool_calls,
            },
        }
        if error is not None:
            payload["error"] = dict(error)
        if oracle is not None:
            payload["oracle"] = dict(oracle)
        return self._emit(EventType.RUN_END.value, payload, make_actor("runtime", "run"))

    # -- nondeterminism ---------------------------------------------------------------------

    def _boundary_value(
        self,
        event_type: str,
        actor_name: str,
        base: Mapping[str, Any],
        value_key: str,
        live: Callable[[], Any],
        adjust: Callable[[Any], Any] | None = None,
    ) -> Any:
        exp = self._expected()
        if (
            exp is not None
            and exp["event_type"] == event_type
            and exp["actor"]["name"] == actor_name
            and isinstance(exp["payload"], dict)
            and value_key in exp["payload"]
            and {k: v for k, v in exp["payload"].items() if k != value_key} == dict(base)
        ):
            value = exp["payload"][value_key]
        else:
            value = live()
        if adjust is not None:
            value = adjust(value)
        self._emit(event_type, {**base, value_key: value}, make_actor("runtime", actor_name))
        return value

    def clock_ns(self, source: str = "wall") -> int:
        live = _clock.wall_ns if source == "wall" else _clock.monotonic_ns
        value = self._boundary_value(
            EventType.CLOCK_READ.value, f"clock.{source}", {"source": source}, "value_ns",
            lambda: encode_int(live()),
            adjust=lambda v: encode_int(self._clock_adjust(decode_int(v))),
        )
        return decode_int(value)

    def rng_random(self) -> float:
        value = self._boundary_value(
            EventType.RNG_SAMPLE.value, "rng.random", {"kind": "random", "op": "random"}, "value",
            self.live_random.random,
        )
        return float(value)

    def rng_randint(self, a: int, b: int) -> int:
        value = self._boundary_value(
            EventType.RNG_SAMPLE.value, "rng.random",
            {"kind": "random", "op": "randint", "args": [a, b]}, "value",
            lambda: self.live_random.randint(a, b),
        )
        return int(value)

    def rng_index(self, n: int) -> int:
        value = self._boundary_value(
            EventType.RNG_SAMPLE.value, "rng.random",
            {"kind": "random", "op": "choice", "args": [n]}, "value",
            lambda: self.live_random.randrange(n),
        )
        return int(value)

    def rng_randbytes(self, n: int) -> bytes:
        value = self._boundary_value(
            EventType.RNG_SAMPLE.value, "rng.randbytes", {"kind": "randbytes", "args": [n]},
            "value", lambda: tag_bytes(self._live_bytes(n)),
        )
        return untag_bytes(value)

    def rng_uuid4(self) -> nondet.uuid.UUID:
        value = self._boundary_value(
            EventType.RNG_SAMPLE.value, "rng.uuid4", {"kind": "uuid4"}, "value",
            self._live_uuid4,
        )
        return nondet.uuid.UUID(value)

    def env_read(self, name: str) -> str | None:
        value = self._boundary_value(
            EventType.RNG_SAMPLE.value, "env", {"kind": "env", "name": name}, "value",
            lambda: nondet.real_env(name),
        )
        return None if value is None else str(value)

    # -- model calls --------------------------------------------------------------------------

    def next_call_id(self) -> str:
        self._call_counter += 1
        return f"c_{self._call_counter:04d}"

    def llm(
        self,
        request: Mapping[str, Any],
        call: LLMCall,
        *,
        name: str | None = None,
        normalizer: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record (or serve) one model call. request/response are normalized, provider-neutral."""
        if normalizer is None:
            normalizer = {"core.llm": {"version": "1", "stripped_fields": []}}
        self.normalizers.update(normalizer)
        actor_name = name or f"{request.get('provider', 'llm')}:{request.get('model', '')}"
        self.last_llm_call_id = call_id = self.next_call_id()
        actor = make_actor("llm", actor_name, call_id)
        req = self._emit(EventType.LLM_REQUEST.value, dict(request), actor)
        t0 = _clock.perf_ns()
        response = self._llm_response(call)
        self._emit(
            EventType.LLM_RESPONSE.value, response, actor,
            causal_refs=(req["event_hash"],), duration_ns=_clock.perf_ns() - t0,
        )
        self.llm_calls += 1
        return dict(response)

    def wrap_llm(self, client: Any, *, provider: str = "openai-compatible") -> Any:
        """Proxy an OpenAI-compatible client (client.chat.completions.create)."""
        from merkletape.adapters.openai_compat import OpenAICompatProxy

        return OpenAICompatProxy(self, client, provider=provider)

    # -- tools ----------------------------------------------------------------------------------

    @overload
    def tool(self, fn: F) -> F: ...

    @overload
    def tool(
        self,
        fn: None = None,
        *,
        effect: Effect | str = DEFAULT_EFFECT,
        name: str | None = None,
        state_probe: StateProbe | None = None,
        schema: Mapping[str, Any] | None = None,
        idempotency_key: IdempotencyKey | None = None,
        compensator: Compensator | None = None,
    ) -> Callable[[F], F]: ...

    def tool(
        self,
        fn: F | None = None,
        *,
        effect: Effect | str = DEFAULT_EFFECT,
        name: str | None = None,
        state_probe: StateProbe | None = None,
        schema: Mapping[str, Any] | None = None,
        idempotency_key: IdempotencyKey | None = None,
        compensator: Compensator | None = None,
    ) -> F | Callable[[F], F]:
        """Wrap a callable as a recorded tool. Undeclared effect classes default to IRREVERSIBLE.

        idempotency_key(args) is recorded on TOOL_CALL (IDEMPOTENT tools); compensator(args,
        result) undoes a REVERSIBLE call when a fork is allowed to run it live.
        """

        def decorate(f: F) -> F:
            tool_name = name or f.__name__
            spec = ToolSpec(
                name=tool_name,
                effect=Effect(effect),
                schema_digest=payload_digest(tool_schema(f, tool_name, schema)),
                signature=inspect.signature(f),
                state_probe=state_probe,
                idempotency_key=idempotency_key,
                compensator=compensator,
            )
            existing = self.tools.get(tool_name)
            if existing is not None and existing.effect != spec.effect:
                raise ValueError(f"tool {tool_name!r} registered with conflicting effect classes")
            self.tools[tool_name] = spec

            @functools.wraps(f)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                return self._call_tool(spec, f, args, kwargs)

            return wrapper  # type: ignore[return-value]

        return decorate(fn) if fn is not None else decorate

    def _call_tool(
        self, spec: ToolSpec, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        bound = spec.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments: dict[str, Any] = {}
        for pname, value in bound.arguments.items():
            if spec.signature.parameters[pname].kind is inspect.Parameter.VAR_POSITIONAL:
                value = list(value)
            arguments[pname] = value
        call_id = self.next_call_id()
        actor = make_actor("tool", spec.name, call_id)
        payload: dict[str, Any] = {
            "tool": spec.name,
            "args": arguments,
            "tool_schema_digest": spec.schema_digest,
        }
        if spec.idempotency_key is not None:
            payload["idempotency_key"] = str(spec.idempotency_key(arguments))
        before = self._state_before(spec, arguments)
        if before is not None:
            payload["state_before"] = before
        call_env = self._emit(
            EventType.TOOL_CALL.value, payload, actor, side_effect_class=spec.effect.value
        )
        t0 = _clock.perf_ns()
        result, exc = self._tool_outcome(spec, fn, args, kwargs, arguments)
        self._emit(
            EventType.TOOL_RESULT.value, result, actor, side_effect_class=spec.effect.value,
            causal_refs=(call_env["event_hash"],), duration_ns=_clock.perf_ns() - t0,
        )
        self.tool_calls += 1
        if result.get("status") == "error":
            if exc is not None:
                raise exc
            err = result.get("error") or {}
            raise recorded_exception(
                str(err.get("type", "Error")), str(err.get("message", "")), err
            )
        return result.get("result")

    # -- policy digests ---------------------------------------------------------------------------

    def effect_policy(self) -> dict[str, str]:
        return {n: s.effect.value for n, s in sorted(self.tools.items())}

    def tool_schemas(self) -> dict[str, str]:
        return {n: s.schema_digest for n, s in sorted(self.tools.items())}

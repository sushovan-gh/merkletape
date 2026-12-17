"""Boundary API shared by the recorder and the offline replayer."""

from __future__ import annotations

import asyncio
import functools
import inspect
import random
from collections.abc import Awaitable, Callable, Mapping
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
AsyncLLMCall = Callable[[], Awaitable[Mapping[str, Any]]]
#: A normalized model response may carry informational observation data under this key (for
#: example the chunking of a streamed response). It is moved into the event's obs.info and is
#: never part of the hashed payload.
OBS_INFO_KEY = "_merkletape_obs"
#: How many scheduler turns a concurrent tool call waits for its recorded position on replay.
_MAX_TURN_SPINS = 10_000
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
    #: False when this mode never contacts live executors (OFFLINE_REPLAY), so adapters can
    #: skip opening connections to tool servers altogether.
    live_capable = True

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
        #: Replay re-imposes the recorded order of concurrent tool calls (section 8, item 1).
        self.reimpose_order = True
        self._current_call_id: str | None = None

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
        obs_info: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def _executes_tool(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> bool:
        """Whether the real executor runs for the tool call just emitted (async tools await it
        before the outcome is decided)."""
        raise NotImplementedError

    def _executes_llm(self) -> bool:
        """Whether the real model client runs for the request just emitted."""
        raise NotImplementedError

    def _hold_tool_context(self) -> Any:
        """Detach per-call state while an async tool awaits (other tasks may interleave)."""
        return None

    def _resume_tool_context(self, ctx: Any) -> None:
        return None

    def _turn_ready(
        self, event_type: str, name: str, call_id: str | None, args: Any
    ) -> bool:
        """Replay of concurrent tool calls: True when this event may be emitted now."""
        return True

    async def _await_turn(
        self, event_type: str, name: str, call_id: str | None, args: Any
    ) -> None:
        for _ in range(_MAX_TURN_SPINS):
            if self._turn_ready(event_type, name, call_id, args):
                return
            await asyncio.sleep(0)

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

    def _llm_request_event(
        self,
        request: Mapping[str, Any],
        name: str | None,
        normalizer: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if normalizer is None:
            normalizer = {"core.llm": {"version": "1", "stripped_fields": []}}
        self.normalizers.update(normalizer)
        actor_name = name or f"{request.get('provider', 'llm')}:{request.get('model', '')}"
        self.last_llm_call_id = call_id = self.next_call_id()
        actor = make_actor("llm", actor_name, call_id)
        req = self._emit(EventType.LLM_REQUEST.value, dict(request), actor)
        return actor, req

    def _llm_response_event(
        self, actor: Mapping[str, Any], req: Mapping[str, Any], call: LLMCall, t0: int
    ) -> dict[str, Any]:
        response = self._llm_response(call)
        info: Mapping[str, Any] | None = None
        if isinstance(response, Mapping) and OBS_INFO_KEY in response:
            response = dict(response)
            info = response.pop(OBS_INFO_KEY)
        self._emit(
            EventType.LLM_RESPONSE.value, response, actor,
            causal_refs=(req["event_hash"],), duration_ns=_clock.perf_ns() - t0, obs_info=info,
        )
        self.llm_calls += 1
        return dict(response)

    def llm(
        self,
        request: Mapping[str, Any],
        call: LLMCall,
        *,
        name: str | None = None,
        normalizer: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record (or serve) one model call. request/response are normalized, provider-neutral."""
        actor, req = self._llm_request_event(request, name, normalizer)
        return self._llm_response_event(actor, req, call, _clock.perf_ns())

    async def allm(
        self,
        request: Mapping[str, Any],
        acall: AsyncLLMCall,
        *,
        name: str | None = None,
        normalizer: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Async llm(): the model client is awaited only when this mode really calls it."""
        actor, req = self._llm_request_event(request, name, normalizer)
        t0 = _clock.perf_ns()
        call: LLMCall = _not_executed
        if self._executes_llm():
            response = await acall()

            def call() -> Mapping[str, Any]:
                return response

        return self._llm_response_event(actor, req, call, t0)

    def wrap_llm(self, client: Any, *, provider: str = "openai-compatible") -> Any:
        """Proxy an OpenAI-compatible client (client.chat.completions.create)."""
        from merkletape.adapters.openai_compat import OpenAICompatProxy

        return OpenAICompatProxy(self, client, provider=provider)

    # -- tools ----------------------------------------------------------------------------------

    def register_tool(
        self,
        name: str,
        *,
        effect: Effect | str = DEFAULT_EFFECT,
        schema: Any = None,
        state_probe: StateProbe | None = None,
        idempotency_key: IdempotencyKey | None = None,
        compensator: Compensator | None = None,
        signature: inspect.Signature | None = None,
    ) -> ToolSpec:
        """Declare a tool that is not a Python function of the agent (an MCP tool, a framework
        tool object). schema is what tool_schema_digest is computed over."""
        spec = ToolSpec(
            name=name,
            effect=Effect(effect),
            schema_digest=payload_digest(schema if schema is not None else {"name": name}),
            signature=signature or inspect.Signature(),
            state_probe=state_probe,
            idempotency_key=idempotency_key,
            compensator=compensator,
        )
        existing = self.tools.get(name)
        if existing is not None and existing.effect != spec.effect:
            raise ValueError(f"tool {name!r} registered with conflicting effect classes")
        self.tools[name] = spec
        return spec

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
        """Wrap a callable (sync or async) as a recorded tool. Undeclared effect classes default
        to IRREVERSIBLE.

        idempotency_key(args) is recorded on TOOL_CALL (IDEMPOTENT tools); compensator(args,
        result) undoes a REVERSIBLE call when a fork is allowed to run it live.
        """

        def decorate(f: F) -> F:
            tool_name = name or f.__name__
            spec = self.register_tool(
                tool_name,
                effect=effect,
                schema=tool_schema(f, tool_name, schema),
                state_probe=state_probe,
                idempotency_key=idempotency_key,
                compensator=compensator,
                signature=inspect.signature(f),
            )
            if inspect.iscoroutinefunction(f):

                @functools.wraps(f)
                async def awrapper(*args: Any, **kwargs: Any) -> Any:
                    arguments = self._bind(spec, args, kwargs)
                    return await self._arun_tool(spec, f, args, kwargs, arguments)

                return awrapper  # type: ignore[return-value]

            @functools.wraps(f)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                return self._call_tool(spec, f, args, kwargs)

            return wrapper  # type: ignore[return-value]

        return decorate(fn) if fn is not None else decorate

    def invoke_tool(
        self, spec: ToolSpec, executor: Callable[..., Any], arguments: Mapping[str, Any]
    ) -> Any:
        """Call a registered tool whose executor takes the arguments as keywords."""
        args = dict(arguments)
        return self._run_tool(spec, executor, (), dict(args), args)

    async def ainvoke_tool(
        self, spec: ToolSpec, executor: Callable[..., Awaitable[Any]], arguments: Mapping[str, Any]
    ) -> Any:
        """Async invoke_tool(); the executor is awaited only when this mode really runs it."""
        args = dict(arguments)
        return await self._arun_tool(spec, executor, (), dict(args), args)

    def _bind(
        self, spec: ToolSpec, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        bound = spec.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments: dict[str, Any] = {}
        for pname, value in bound.arguments.items():
            if spec.signature.parameters[pname].kind is inspect.Parameter.VAR_POSITIONAL:
                value = list(value)
            arguments[pname] = value
        return arguments

    def _call_tool(
        self, spec: ToolSpec, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        return self._run_tool(spec, fn, args, kwargs, self._bind(spec, args, kwargs))

    def _tool_call_event(
        self, spec: ToolSpec, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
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
        return actor, call_env

    def _tool_result_event(
        self,
        spec: ToolSpec,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        arguments: dict[str, Any],
        actor: Mapping[str, Any],
        call_env: Mapping[str, Any],
        t0: int,
    ) -> Any:
        self._current_call_id = actor.get("call_id")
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

    def _run_tool(
        self,
        spec: ToolSpec,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        arguments: dict[str, Any],
    ) -> Any:
        actor, call_env = self._tool_call_event(spec, arguments)
        return self._tool_result_event(
            spec, fn, args, kwargs, arguments, actor, call_env, _clock.perf_ns()
        )

    async def _arun_tool(
        self,
        spec: ToolSpec,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        arguments: dict[str, Any],
    ) -> Any:
        await self._await_turn(EventType.TOOL_CALL.value, spec.name, None, arguments)
        actor, call_env = self._tool_call_event(spec, arguments)
        t0 = _clock.perf_ns()
        runner: Callable[..., Any] = _not_executed
        if self._executes_tool(spec, arguments):
            held = self._hold_tool_context()
            try:
                value = await fn(*args, **kwargs)
            except Exception as exc:
                failure = exc

                def runner(*_a: Any, **_k: Any) -> Any:
                    raise failure
            else:
                def runner(*_a: Any, **_k: Any) -> Any:
                    return value
            await self._await_turn(EventType.TOOL_RESULT.value, spec.name, actor["call_id"], None)
            self._resume_tool_context(held)
        else:
            held = self._hold_tool_context()
            await asyncio.sleep(0)  # the suspension point a real executor would have
            await self._await_turn(EventType.TOOL_RESULT.value, spec.name, actor["call_id"], None)
            self._resume_tool_context(held)
        return self._tool_result_event(
            spec, runner, args, kwargs, arguments, actor, call_env, t0
        )

    # -- policy digests ---------------------------------------------------------------------------

    def effect_policy(self) -> dict[str, str]:
        return {n: s.effect.value for n, s in sorted(self.tools.items())}

    def tool_schemas(self) -> dict[str, str]:
        return {n: s.schema_digest for n, s in sorted(self.tools.items())}


def _not_executed(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("the real executor is not invoked in this mode")

"""Record mode: every boundary crossing is appended to a hash-chained .mtape run."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from merkletape.core import _clock
from merkletape.core.canonical import normalized
from merkletape.core.certificate import GuardDetection
from merkletape.core.events import Effect
from merkletape.core.hashing import payload_digest
from merkletape.core.manifest import environment_fingerprint
from merkletape.core.signing import SigningKey
from merkletape.core.store.bundle import DirBundle, create_bundle
from merkletape.core.store.writer import RunWriter
from merkletape.runtime.nondet import BoundaryGuard
from merkletape.runtime.session import LLMCall, Session, ToolSpec, error_info, run_start_payload

Agent = Callable[[Session, Any], Any]


def new_run_id() -> str:
    """Random 64-bit run id with the r_ prefix (not a recorded nondeterminism source)."""
    return "r_" + os.urandom(8).hex()


class Recorder(Session):
    """Context manager that records one run into a directory bundle."""

    mode = "RECORD"

    def __init__(
        self,
        path: str | Path,
        *,
        agent_name: str = "agent",
        entrypoint: str | None = None,
        task_input: Any = None,
        config: Any = None,
        signing_key: SigningKey | None = None,
        packages: Mapping[str, str] | None = None,
        adapter: str = "core",
        guard: BoundaryGuard | str | None = None,
        run_id: str | None = None,
    ) -> None:
        super().__init__(run_id or new_run_id())
        self.path = Path(path)
        self.signing_key = signing_key
        self.packages = dict(packages or {})
        self.adapter = adapter
        self._start_payload = run_start_payload(
            agent_name=agent_name, entrypoint=entrypoint, task_input=task_input,
            config=config, adapter=adapter,
        )
        self.guard = BoundaryGuard(guard) if isinstance(guard, str) else guard
        self.manifest: dict[str, Any] | None = None
        self.bundle: DirBundle | None = None
        self._writer: RunWriter | None = None
        self._output: Any = None
        self._guard_cm: AbstractContextManager[Any] = nullcontext()

    # Session hooks ----------------------------------------------------------------------------

    @property
    def writer(self) -> RunWriter:
        if self._writer is None:
            raise RuntimeError("Recorder is not active; use it as a context manager")
        return self._writer

    @property
    def next_seq(self) -> int:
        return self.writer.next_seq

    @property
    def event_count(self) -> int:
        return len(self.writer.events)

    @property
    def events(self) -> list[dict[str, Any]]:
        return self.writer.events

    @property
    def guard_detections(self) -> list[GuardDetection]:
        return list(self.guard.detections) if self.guard else []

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
        return self.writer.append(
            event_type, payload, actor, side_effect_class=side_effect_class,
            causal_refs=causal_refs, duration_ns=duration_ns, info=obs_info,
        )

    def _executes_tool(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> bool:
        return True

    def _executes_llm(self) -> bool:
        return True

    def _llm_response(self, call: LLMCall) -> Any:
        return normalized(dict(call()))

    def _state_before(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> dict[str, Any] | None:
        if spec.state_probe is None or spec.probe_name is None:
            return None
        return spec.state_probe(arguments).to_payload(spec.probe_name)

    def _tool_outcome(
        self, spec: ToolSpec, fn: Callable[..., Any], args: tuple[Any, ...],
        kwargs: dict[str, Any], arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], BaseException | None]:
        exc: BaseException | None = None
        try:
            value = fn(*args, **kwargs)
            payload: dict[str, Any] = {"status": "ok", "result": value}
        except Exception as e:  # recorded, then re-raised to the agent
            exc = e
            payload = {"status": "error", "error": error_info(e)}
        if spec.state_probe is not None and spec.probe_name is not None:
            after = spec.state_probe(arguments).to_payload(spec.probe_name)
            payload["state_after"] = after
            before = self.events[-1]["payload"].get("state_before")
            if spec.effect is Effect.READ_ONLY and before and before["digest"] != after["digest"]:
                self.warnings.append(
                    f"CONTRACT_VIOLATION: READ_ONLY tool {spec.name!r} changed state "
                    f"(seq {self.events[-1]['seq']})"
                )
        # Fails loudly on non-JSON results; the agent gets exactly what a replay would serve.
        return normalized(payload), exc

    # lifecycle --------------------------------------------------------------------------------

    def set_output(self, value: Any) -> None:
        self._output = value

    def __enter__(self) -> Recorder:
        self.bundle = create_bundle(self.path)
        self._writer = RunWriter(self.bundle, self.run_id)
        self._guard_cm = self.guard if self.guard is not None else nullcontext()
        self._guard_cm.__enter__()
        self._activate()
        self.start(self._start_payload)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            if exc is None:
                self.finish("success", self._output)
            elif isinstance(exc, Exception):
                self.finish("error", None, error_info(exc))
            else:
                self.finish("aborted", None, error_info(exc))
            fingerprint = environment_fingerprint(
                packages=self.packages,
                adapter=self.adapter,
                tool_schemas_digest=payload_digest(self.tool_schemas()),
            )
            self.manifest = self.writer.finalize(
                environment_fingerprint=fingerprint,
                effect_policy_digest=payload_digest(self.effect_policy()),
                normalizers=self.normalizers,
                signing_key=self.signing_key,
            )
        finally:
            self.writer.close()
            self._deactivate()
            self._guard_cm.__exit__(exc_type, exc, tb)


def record(path: str | Path, **kwargs: Any) -> Recorder:
    """mt.record(path, ...) -> context manager (see Recorder for keyword arguments)."""
    return Recorder(path, **kwargs)


@dataclass(frozen=True)
class RunResult:
    path: Path
    run_id: str
    output: Any
    manifest: dict[str, Any]
    warnings: list[str]
    guard_detections: list[GuardDetection]
    duration_ns: int


def entrypoint_of(agent: Callable[..., Any]) -> str:
    return f"{agent.__module__}:{agent.__qualname__}"


def run(
    path: str | Path,
    agent: Agent,
    task_input: Any = None,
    **kwargs: Any,
) -> RunResult:
    """Record agent(session, task_input) into the bundle at path."""
    kwargs.setdefault("agent_name", getattr(agent, "__name__", "agent"))
    kwargs.setdefault("entrypoint", entrypoint_of(agent))
    rec = Recorder(path, task_input=task_input, **kwargs)
    t0 = _clock.perf_ns()
    with rec:
        output = agent(rec, task_input)
        rec.set_output(output)
    assert rec.manifest is not None
    return RunResult(
        path=rec.path,
        run_id=rec.run_id,
        output=output,
        manifest=rec.manifest,
        warnings=list(rec.warnings),
        guard_detections=rec.guard_detections,
        duration_ns=_clock.perf_ns() - t0,
    )

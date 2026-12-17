"""OFFLINE_REPLAY: re-execute agent code against a trace server and certify the result.

Model responses, tool results, clock, RNG and env values are served from the recording. The
real LLM client and tool executors are never invoked: the boundary API obtains values only from
the trace in this mode. The first event whose hash differs from the recording stops the agent
and is classified into a typed divergence reason.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from merkletape.core.certificate import (
    ClassifierContext,
    DivergenceReason,
    GuardDetection,
    ReplayCertificate,
    ReplayMode,
    pre_replay_divergence,
)
from merkletape.core.events import EventType, is_redacted, is_system_event, make_event
from merkletape.core.hashing import payload_digest
from merkletape.core.manifest import environment_fingerprint
from merkletape.core.signing import SigningKey
from merkletape.core.store.bundle import BundleError, DirBundle, open_bundle
from merkletape.core.verify import (
    InvalidReason,
    VerifyResult,
    lineage_events,
    load_events,
    verify_run_full,
)
from merkletape.runtime.nondet import BoundaryGuard
from merkletape.runtime.session import (
    LLMCall,
    NotReplayableError,
    ReplayStop,
    Session,
    ToolSpec,
    error_info,
)

KNOWN_NORMALIZERS: dict[str, frozenset[str]] = {
    "core.llm": frozenset({"1"}),
    "openai.chat": frozenset({"1"}),
    "mcp.jsonrpc": frozenset({"1"}),
    "langchain.chat": frozenset({"1"}),
    "openai_agents.model": frozenset({"1"}),
}

_UNSET: Any = object()


class Replayer(Session):
    """Trace server: compares every emitted event with the recording and serves recorded values."""

    mode = ReplayMode.OFFLINE_REPLAY.value
    live_capable = False

    def __init__(self, recorded: Sequence[Mapping[str, Any]]) -> None:
        if not recorded:
            raise NotReplayableError("recording has no events")
        first = recorded[0]
        super().__init__(first["run_id"])
        self.recorded = list(recorded)
        self.actual: list[dict[str, Any]] = []
        self.diverged = False
        self._schema = first["schema_version"]
        self._first_seq: int = first["seq"]
        self._first_parent: str = first["parent_event_hash"]
        self._fork_origin = first["fork_origin"]
        #: System events (fork RUN_START, FAULT_INJECTED, ...) below this index are copied.
        self._sync_limit = len(self.recorded)

    @property
    def next_seq(self) -> int:
        return self._first_seq + len(self.actual)

    @property
    def event_count(self) -> int:
        return len(self.actual)

    @property
    def agent_event_count(self) -> int:
        return sum(1 for e in self.actual if not is_system_event(e))

    def _sync(self) -> None:
        """Copy runtime-emitted events of a lineage (agent code never produces them)."""
        while not self.diverged:
            idx = len(self.actual)
            if idx == 0 or idx >= min(self._sync_limit, len(self.recorded)):
                return
            exp = self.recorded[idx]
            if not is_system_event(exp):
                return
            self.actual.append(dict(exp))

    def _expected(self) -> Mapping[str, Any] | None:
        self._sync()
        idx = len(self.actual)
        return self.recorded[idx] if idx < len(self.recorded) else None

    def _stop(self) -> ReplayStop:
        self.diverged = True
        return ReplayStop()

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
        if self.diverged:
            raise ReplayStop()
        expected = self._expected()
        if expected is not None:
            run_id = expected["run_id"]
        else:
            run_id = self.actual[-1]["run_id"] if self.actual else self.run_id
        env = make_event(
            run_id=run_id,
            seq=self.next_seq,
            event_type=event_type,
            parent_event_hash=self.actual[-1]["event_hash"] if self.actual else self._first_parent,
            payload=payload,
            actor=actor,
            causal_refs=causal_refs,
            fork_origin=None if self.actual else self._fork_origin,
            side_effect_class=side_effect_class,
            schema_version=self._schema,
        )
        self.actual.append(env)
        if expected is None or expected["event_hash"] != env["event_hash"]:
            raise self._stop()
        return env

    def _executes_tool(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> bool:
        return False

    def _executes_llm(self) -> bool:
        return False

    @staticmethod
    def _is_turn_of(
        env: Mapping[str, Any], event_type: str, name: str, call_id: str | None, args: Any
    ) -> bool:
        if env["event_type"] != event_type or env["actor"].get("name") != name:
            return False
        if call_id is not None:
            return bool(env["actor"].get("call_id") == call_id)
        payload = env["payload"]
        if not isinstance(payload, Mapping):
            return False
        try:
            return payload_digest(payload.get("args")) == payload_digest(args)
        except (TypeError, ValueError):
            return False

    def _turn_ready(
        self, event_type: str, name: str, call_id: str | None, args: Any
    ) -> bool:
        """A concurrent tool event waits while the recording has another event next and this
        one later; with reimpose_order off, events are compared in live completion order."""
        if not self.reimpose_order or self.diverged:
            return True
        exp = self._expected()
        if exp is None or self._is_turn_of(exp, event_type, name, call_id, args):
            return True
        later = self.recorded[len(self.actual) + 1:]
        return not any(self._is_turn_of(e, event_type, name, call_id, args) for e in later)

    def _served(self, event_type: str) -> Mapping[str, Any]:
        exp = self._expected()
        if exp is None or exp["event_type"] != event_type:
            raise self._stop()
        if is_redacted(exp["payload"]):
            raise NotReplayableError(f"event seq {exp['seq']} is redacted and cannot be replayed")
        return exp

    def _llm_response(self, call: LLMCall) -> Any:
        return self._served(EventType.LLM_RESPONSE.value)["payload"]

    def _state_before(self, spec: ToolSpec, arguments: Mapping[str, Any]) -> dict[str, Any] | None:
        exp = self._expected()
        if (
            exp is not None
            and exp["event_type"] == EventType.TOOL_CALL.value
            and exp["actor"]["name"] == spec.name
            and isinstance(exp["payload"], dict)
            and "state_before" in exp["payload"]
        ):
            before: dict[str, Any] = exp["payload"]["state_before"]
            return before
        return None

    def _tool_outcome(
        self, spec: ToolSpec, fn: Callable[..., Any], args: tuple[Any, ...],
        kwargs: dict[str, Any], arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], BaseException | None]:
        # The real executor (fn) is deliberately unreachable here.
        if not self.reimpose_order:
            # Results stay virtualized per call; only their recorded order is not re-imposed.
            exp = self._expected()
            pos = len(self.actual)
            for env in [*self.recorded[pos:], *self.recorded[:pos]]:
                if (
                    env["event_type"] == EventType.TOOL_RESULT.value
                    and env["actor"].get("call_id") == self._current_call_id
                    and env["actor"].get("name") == spec.name
                ):
                    return dict(env["payload"]), None
            if exp is None:
                raise self._stop()
        return dict(self._served(EventType.TOOL_RESULT.value)["payload"]), None


@dataclass(frozen=True)
class ReplayResult:
    certificate: ReplayCertificate
    verify_result: VerifyResult
    recorded: list[dict[str, Any]]
    actual: list[dict[str, Any]]
    detections: list[GuardDetection]
    output: Any
    cert_path: Path | None

    @property
    def matched(self) -> bool:
        return self.certificate.data["verdict"] == "MATCH"


def installed_versions(names: Sequence[str]) -> dict[str, str]:
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not-installed"
    return out


def replay(
    path: str | Path,
    agent: Callable[[Session, Any], Any],
    *,
    run_id: str | None = None,
    signing_key: SigningKey | None = None,
    guard: str = "lenient",
    store: bool = True,
    cert_path: str | Path | None = None,
    packages: Mapping[str, str] | None = None,
    task_input: Any = _UNSET,
    reimpose_order: bool = True,
) -> ReplayResult:
    """Replay agent(session, task_input) offline against a recorded run and issue a certificate.

    guard: "off", "lenient" (record direct time/RNG/env reads) or "strict" (reject them).
    reimpose_order: serve concurrent tool calls in their recorded order (default). False
    compares them in live completion order, which exposes ORDERING_DIVERGENCE (B2/B3).
    """
    bundle = open_bundle(path)
    if run_id is None:
        ids = bundle.run_ids()
        if len(ids) != 1:
            raise BundleError(f"bundle has {len(ids)} runs; pass run_id explicitly")
        run_id = ids[0]
    verified = verify_run_full(bundle, run_id)
    vr = verified.result
    recorded = verified.events if vr.ok else load_events(bundle, run_id)
    if vr.ok and recorded[0]["fork_origin"] is not None:
        recorded = lineage_events(bundle, run_id)  # a fork replays its whole lineage
    manifest = verified.manifest or bundle.manifest(run_id)
    if manifest is None:
        raise NotReplayableError(f"run {run_id} has no manifest; nothing to certify against")
    rec_fp = manifest.get("environment_fingerprint") or {}
    rec_packages = dict(rec_fp.get("packages") or {})
    replay_packages = dict(packages) if packages is not None else installed_versions(
        sorted(rec_packages)
    )
    fingerprint = environment_fingerprint(
        packages=replay_packages, adapter=str(rec_fp.get("adapter", "core"))
    )

    pre: dict[str, Any] | None = None
    if not vr.ok:
        reason = (
            DivergenceReason.SCHEMA_VERSION_MISMATCH
            if vr.reason is InvalidReason.UNSUPPORTED_SCHEMA_VERSION
            else DivergenceReason.TAMPERED_TRACE
        )
        pre = pre_replay_divergence(reason, vr.seq, recorded, vr.summary())
    else:
        for norm, info in (manifest.get("normalizers") or {}).items():
            version = info.get("version") if isinstance(info, dict) else None
            if version not in KNOWN_NORMALIZERS.get(norm, frozenset()):
                pre = pre_replay_divergence(
                    DivergenceReason.SCHEMA_VERSION_MISMATCH, None, recorded,
                    f"normalizer {norm} v{version}",
                )
                break

    detections: list[GuardDetection] = []
    actual: list[dict[str, Any]] = []
    output: Any = None
    if pre is None:
        rp = Replayer(recorded)
        rp.reimpose_order = reimpose_order
        if task_input is _UNSET:
            start_payload = recorded[0]["payload"]
            if isinstance(start_payload, dict):
                task_input = start_payload.get("task_input")
            else:
                task_input = None
        guard_obj = BoundaryGuard(guard) if guard != "off" else None
        guard_cm: AbstractContextManager[Any] = guard_obj if guard_obj else nullcontext()
        status, error = "success", None
        rp._activate()
        try:
            with guard_cm:
                try:
                    if is_redacted(recorded[0]["payload"]):
                        raise NotReplayableError("RUN_START payload is redacted")
                    rp.start(recorded[0]["payload"])
                    output = agent(rp, task_input)
                except ReplayStop:
                    pass
                except NotReplayableError:
                    raise
                except Exception as exc:
                    status, error = "error", error_info(exc)
                    output = None
                if not rp.diverged:
                    try:
                        rp.finish(status, output, error)
                    except ReplayStop:
                        pass
        finally:
            rp._deactivate()
        actual = rp.actual
        detections = list(guard_obj.detections) if guard_obj else []

    cert = ReplayCertificate.issue(
        manifest=manifest,
        recorded=recorded,
        actual=actual,
        environment_fingerprint=fingerprint,
        mode=ReplayMode.OFFLINE_REPLAY,
        ctx=ClassifierContext(rec_packages, replay_packages, detections),
        pre_divergence=pre,
        signing_key=signing_key,
    )
    written: Path | None = None
    if cert_path is not None:
        written = cert.save(cert_path)
    if store and isinstance(bundle, DirBundle):
        stored = cert.store_in(bundle)
        written = written or stored
    return ReplayResult(cert, vr, list(recorded), actual, detections, output, written)

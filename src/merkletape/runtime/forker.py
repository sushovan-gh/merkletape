"""HYBRID_FORK: branch a recorded run at seq k with an intervention (docs/architecture.md 3.3).

The child run contains only events from the fork point on. Its first event (RUN_START) commits
fork_origin = {source_run_id, source_event_hash, source_seq, intervention_digest} inside the
hashed header, and its manifest lists the full ancestry, so the child verifies through every
ancestor with only the public key.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from merkletape.core.certificate import ClassifierContext, ReplayMode, classify
from merkletape.core.events import EventType, is_system_event
from merkletape.core.hashing import manifest_digest, payload_digest
from merkletape.core.manifest import environment_fingerprint
from merkletape.core.signing import SigningKey
from merkletape.core.store.bundle import BundleError, DirBundle, open_bundle
from merkletape.core.verify import LineageError, lineage_events
from merkletape.runtime.guard import GuardPolicy
from merkletape.runtime.guarded import (
    ForkError,
    GuardedSession,
    Intervention,
    MockLLM,
    OracleFn,
    execute,
)
from merkletape.runtime.replayer import installed_versions
from merkletape.runtime.session import Session

_UNSET: Any = object()


@dataclass(frozen=True)
class ForkResult:
    path: Path
    run_id: str
    source_run_id: str
    at: int
    fork_origin: dict[str, Any]
    intervention: dict[str, Any]
    status: str
    output: Any
    error: dict[str, str] | None
    oracle: dict[str, Any] | None
    events: list[dict[str, Any]]
    manifest: dict[str, Any]
    guard: dict[str, Any]
    faults: list[dict[str, Any]]

    @property
    def tool_calls(self) -> int:
        """Agent tool calls in the child run, i.e. after the fork point (compensations excluded)."""
        return sum(
            1 for e in self.events
            if e["event_type"] == EventType.TOOL_CALL.value and not is_system_event(e)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "source_run_id": self.source_run_id,
            "at": self.at,
            "fork_origin": self.fork_origin,
            "intervention": self.intervention,
            "status": self.status,
            "output": self.output,
            "error": self.error,
            "oracle": self.oracle,
            "events": len(self.events),
            "tool_calls_after_fork": self.tool_calls,
            "guard": self.guard,
            "faults": self.faults,
        }


def writable_bundle(path: str | Path) -> DirBundle:
    bundle = open_bundle(path)
    if not isinstance(bundle, DirBundle):
        raise BundleError("forks are written into a directory bundle; unpack the .zip first")
    return bundle


def single_run_id(bundle: DirBundle, run_id: str | None) -> str:
    if run_id is not None:
        return run_id
    ids = bundle.run_ids()
    if len(ids) != 1:
        raise BundleError(f"bundle has {len(ids)} runs; pass run_id explicitly")
    return ids[0]


def load_lineage(bundle: DirBundle, run_id: str) -> list[dict[str, Any]]:
    try:
        return lineage_events(bundle, run_id)
    except LineageError as exc:
        raise ForkError(f"source run {run_id} does not verify: {exc}") from exc


def _discard(session: GuardedSession) -> None:
    """Remove a child run this fork attempt started but could not complete."""
    if session.writer is None:
        return
    session.writer.close()
    events_path = session.bundle.events_path(session.child_run_id)
    events_path.unlink(missing_ok=True)
    try:
        events_path.parent.rmdir()
    except OSError:
        pass


def fork(
    path: str | Path,
    agent: Callable[[Session, Any], Any],
    *,
    at: int,
    run_id: str | None = None,
    intervention: Intervention | None = None,
    policy: GuardPolicy | None = None,
    llm_policy: str = "recorded_then_live",
    mock_llm: MockLLM | None = None,
    seed: int = 0,
    signing_key: SigningKey | None = None,
    oracle: OracleFn | None = None,
    oracle_name: str = "oracle",
    task_input: Any = _UNSET,
    child_run_id: str | None = None,
    lineage: Sequence[Mapping[str, Any]] | None = None,
) -> ForkResult:
    """Fork the run at seq `at`: replay 0..at-1 offline, then continue in HYBRID_FORK."""
    bundle = writable_bundle(path)
    run_id = single_run_id(bundle, run_id)
    events = list(lineage) if lineage is not None else load_lineage(bundle, run_id)
    if not 1 <= at < len(events):
        raise ForkError(f"--at must be within 1..{len(events) - 1} (lineage of {run_id})")
    if is_system_event(events[at]):
        raise ForkError(f"seq {at} is a runtime-emitted {events[at]['event_type']} event")
    iv = intervention or Intervention()
    target = events[at]["event_type"]
    if iv.kind in ("tool_result", "fault") and target != EventType.TOOL_RESULT.value:
        raise ForkError(f"a {iv.kind} intervention needs a TOOL_RESULT at seq {at}, not {target}")
    if iv.kind == "llm_response" and target != EventType.LLM_RESPONSE.value:
        raise ForkError(f"an llm_response intervention needs an LLM_RESPONSE at seq {at}")
    root = events[0]["payload"]
    if task_input is _UNSET:
        task_input = root.get("task_input") if isinstance(root, dict) else None
    session = GuardedSession(
        events, bundle=bundle, mode=ReplayMode.HYBRID_FORK, fork_at=at, intervention=iv,
        policy=policy, llm_policy=llm_policy, mock_llm=mock_llm, seed=seed,
        child_run_id=child_run_id, oracle=oracle, oracle_name=oracle_name,
    )
    try:
        ex = execute(session, agent, task_input, root)
    except ForkError:
        _discard(session)
        raise
    if ex.prefix_diverged:
        div = classify(events[:at], session.actual, ClassifierContext())
        reason = div["divergence_reason"] if div else "UNKNOWN"
        seq = div["first_divergent_seq"] if div else None
        _discard(session)
        raise ForkError(f"prefix replay diverged at seq {seq} ({reason}); cannot fork")
    writer = session.writer
    if writer is None:
        raise ForkError(f"the agent finished before reaching seq {at}")
    fo = dict(writer.fork_origin or {})
    owner = bundle.manifest(fo["source_run_id"])
    if owner is None:  # pragma: no cover - lineage verification guarantees it
        raise ForkError("source manifest missing")
    ancestors = [
        {
            "run_id": fo["source_run_id"],
            "root_hash": owner["root_hash"],
            "manifest_digest": manifest_digest(owner),
        },
        *owner["ancestors"],
    ]
    fp = owner.get("environment_fingerprint") or {}
    packages = installed_versions(sorted(fp.get("packages") or {}))
    manifest = writer.finalize(
        environment_fingerprint=environment_fingerprint(
            packages=packages,
            adapter=str(fp.get("adapter", "core")),
            tool_schemas_digest=payload_digest(session.tool_schemas()),
        ),
        effect_policy_digest=payload_digest(session.effect_policy()),
        normalizers=session.normalizers or dict(owner.get("normalizers") or {}),
        ancestors=ancestors,
        signing_key=signing_key,
    )
    return ForkResult(
        path=bundle.path,
        run_id=writer.run_id,
        source_run_id=fo["source_run_id"],
        at=at,
        fork_origin=fo,
        intervention=iv.describe(),
        status=ex.status,
        output=ex.output,
        error=ex.error,
        oracle=session.oracle_verdict,
        events=list(writer.events),
        manifest=manifest,
        guard={**session.stats.to_dict(), "unrecorded_reads": ex.unrecorded_reads},
        faults=[e["payload"] for e in session.fault_events],
    )

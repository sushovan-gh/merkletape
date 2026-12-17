"""LIVE_SHADOW: run the agent live next to a recording and certify the comparison (3.3, 3.4).

The model is live (or a mock policy). READ_ONLY tools run live after a staleness check against
the recorded state_before digest; IDEMPOTENT, REVERSIBLE and IRREVERSIBLE tools are virtualized
(recorded result for identical arguments, else a simulator, else blocked). The shadow run is
written to the bundle as a new run; for the comparison its agent-driven events are re-based onto
the recorded run's identity (run_id, seq, parent links) and classified like an offline replay,
so a changed external state surfaces as STALE_EXTERNAL_STATE.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from merkletape.core.certificate import (
    ClassifierContext,
    ReplayCertificate,
    ReplayMode,
    classify,
)
from merkletape.core.events import is_system_event, make_event
from merkletape.core.hashing import ZERO_DIGEST, payload_digest
from merkletape.core.manifest import environment_fingerprint
from merkletape.core.signing import SigningKey
from merkletape.runtime.forker import load_lineage, single_run_id, writable_bundle
from merkletape.runtime.guard import GuardPolicy
from merkletape.runtime.guarded import ForkError, GuardedSession, MockLLM, execute
from merkletape.runtime.replayer import installed_versions
from merkletape.runtime.session import Session
from merkletape.runtime.state import is_stale

_UNSET: Any = object()


def rebase(events: Sequence[Mapping[str, Any]], run_id: str) -> list[dict[str, Any]]:
    """Rebuild envelopes with another run_id and a fresh chain from seq 0 (causal refs remapped)."""
    out: list[dict[str, Any]] = []
    mapping: dict[str, str] = {}
    parent = ZERO_DIGEST
    for i, e in enumerate(events):
        env = make_event(
            run_id=run_id,
            seq=i,
            event_type=e["event_type"],
            parent_event_hash=parent,
            payload=e["payload"],
            actor=e["actor"],
            causal_refs=[mapping.get(c, c) for c in e["causal_refs"]],
            side_effect_class=e["side_effect_class"],
            schema_version=e["schema_version"],
        )
        mapping[e["event_hash"]] = env["event_hash"]
        parent = env["event_hash"]
        out.append(env)
    return out


def _first_stale_index(events: Sequence[Mapping[str, Any]]) -> int | None:
    """Index, among agent-driven events, of the event that follows the first STALE_STATE check."""
    agent_events = 0
    for e in events:
        if is_system_event(e):
            if isinstance(e["payload"], dict) and is_stale(e["payload"]):
                return agent_events
            continue
        agent_events += 1
    return None


@dataclass(frozen=True)
class ShadowResult:
    certificate: ReplayCertificate
    shadow_run_id: str
    events: list[dict[str, Any]]
    guard: dict[str, Any]
    output: Any
    status: str
    cert_path: Path | None

    @property
    def matched(self) -> bool:
        return self.certificate.data["verdict"] == "MATCH"


def shadow(
    path: str | Path,
    agent: Callable[[Session, Any], Any],
    *,
    run_id: str | None = None,
    policy: GuardPolicy | None = None,
    llm_policy: str = "live",
    mock_llm: MockLLM | None = None,
    seed: int = 0,
    signing_key: SigningKey | None = None,
    store: bool = True,
    cert_path: str | Path | None = None,
    task_input: Any = _UNSET,
) -> ShadowResult:
    bundle = writable_bundle(path)
    run_id = single_run_id(bundle, run_id)
    recorded = load_lineage(bundle, run_id)
    if recorded[-1]["run_id"] != run_id or recorded[0]["run_id"] != run_id:
        raise ForkError("LIVE_SHADOW compares against a root run; shadow the fork's source instead")
    manifest = bundle.manifest(run_id)
    assert manifest is not None
    root = recorded[0]["payload"]
    if task_input is _UNSET:
        task_input = root.get("task_input") if isinstance(root, dict) else None
    session = GuardedSession(
        recorded, bundle=bundle, mode=ReplayMode.LIVE_SHADOW, policy=policy,
        llm_policy=llm_policy, mock_llm=mock_llm, seed=seed,
    )
    ex = execute(session, agent, task_input, root)
    assert session.writer is not None
    rec_fp = manifest.get("environment_fingerprint") or {}
    rec_packages = dict(rec_fp.get("packages") or {})
    packages = installed_versions(sorted(rec_packages))
    fingerprint = environment_fingerprint(
        packages=packages, adapter=str(rec_fp.get("adapter", "core")),
        tool_schemas_digest=payload_digest(session.tool_schemas()),
    )
    session.writer.finalize(
        environment_fingerprint=fingerprint,
        effect_policy_digest=payload_digest(session.effect_policy()),
        normalizers=session.normalizers,
        signing_key=signing_key,
    )
    comparable = rebase([e for e in session.child_events if not is_system_event(e)], run_id)
    ctx = ClassifierContext(rec_packages, packages, [])
    divergence = classify(recorded, comparable, ctx)
    stats = session.stats
    pre: dict[str, Any] | None = None
    if divergence is not None:  # compare up to and including the first divergent event
        idx = divergence["first_divergent_seq"] - recorded[0]["seq"]
        comparable = comparable[: idx + 1]
        stale_at = _first_stale_index(session.child_events)
        reason = divergence["divergence_reason"]
        if stale_at is not None and stale_at <= idx and reason != "STALE_EXTERNAL_STATE":
            # A staleness check failed before the divergence: that is its cause (section 3.4).
            pre = {**divergence, "divergence_reason": "STALE_EXTERNAL_STATE",
                   "contributing": [reason, *divergence["contributing"]]}
    cert = ReplayCertificate.issue(
        manifest=manifest,
        recorded=recorded,
        actual=comparable,
        environment_fingerprint=environment_fingerprint(
            packages=packages, adapter=str(rec_fp.get("adapter", "core"))
        ),
        mode=ReplayMode.LIVE_SHADOW,
        ctx=ctx,
        pre_divergence=pre,
        guard={"violations": stats.violations, "stale_state_flags": stats.stale_state_flags},
        signing_key=signing_key,
    )
    written: Path | None = None
    if cert_path is not None:
        written = cert.save(cert_path)
    if store:
        stored = cert.store_in(bundle)
        written = written or stored
    return ShadowResult(
        certificate=cert,
        shadow_run_id=session.child_run_id,
        events=list(session.child_events),
        guard={**stats.to_dict(), "unrecorded_reads": ex.unrecorded_reads},
        output=ex.output,
        status=ex.status,
        cert_path=written,
    )

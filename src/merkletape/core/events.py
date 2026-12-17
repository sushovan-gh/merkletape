"""Event envelope (docs/architecture.md sections 2.2-2.4)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Any

from merkletape.core.canonical import encode_int
from merkletape.core.hashing import event_hash, obs_hash, payload_digest

SCHEMA_VERSION = "merkletape/0.1"
SUPPORTED_SCHEMA_VERSIONS = frozenset({SCHEMA_VERSION})

#: Placeholder for a redacted payload: verifiable but not replayable.
REDACTED: dict[str, Any] = {"$redacted": True}

ENVELOPE_FIELDS = frozenset(
    {
        "schema_version",
        "event_id",
        "run_id",
        "seq",
        "event_type",
        "parent_event_hash",
        "causal_refs",
        "fork_origin",
        "actor",
        "side_effect_class",
        "payload_digest",
        "payload",
        "event_hash",
        "obs",
    }
)
FORK_ORIGIN_FIELDS = frozenset(
    {"source_run_id", "source_event_hash", "source_seq", "intervention_digest"}
)
OBS_FIELDS = frozenset({"wall_clock_ns", "monotonic_ns", "duration_ns", "obs_hash"})
#: Optional observation fields: "info" holds informational, non-replayed host data such as the
#: chunking of a streamed model response (section 5.3, B1).
OBS_OPTIONAL_FIELDS = frozenset({"info"})


class EventType(StrEnum):
    RUN_START = "RUN_START"
    LLM_REQUEST = "LLM_REQUEST"
    LLM_RESPONSE = "LLM_RESPONSE"
    TOOL_CALL = "TOOL_CALL"
    TOOL_RESULT = "TOOL_RESULT"
    STATE_SNAPSHOT = "STATE_SNAPSHOT"
    CLOCK_READ = "CLOCK_READ"
    RNG_SAMPLE = "RNG_SAMPLE"
    FAULT_INJECTED = "FAULT_INJECTED"
    RUN_END = "RUN_END"


class Effect(StrEnum):
    """Side-effect class of a tool (section 3.1). Unknown tools default to IRREVERSIBLE."""

    READ_ONLY = "READ_ONLY"
    IDEMPOTENT = "IDEMPOTENT"
    REVERSIBLE = "REVERSIBLE"
    IRREVERSIBLE = "IRREVERSIBLE"


class Component(StrEnum):
    LLM = "llm"
    TOOL = "tool"
    RUNTIME = "runtime"
    CHAOS = "chaos"


TOOL_EVENT_TYPES = frozenset({EventType.TOOL_CALL.value, EventType.TOOL_RESULT.value})
NONDET_EVENT_TYPES = frozenset({EventType.CLOCK_READ.value, EventType.RNG_SAMPLE.value})
CALL_EVENT_TYPES = frozenset({EventType.LLM_REQUEST.value, EventType.TOOL_CALL.value})
EFFECT_VALUES = frozenset(e.value for e in Effect)
COMPONENT_VALUES = frozenset(c.value for c in Component)


class EventValidationError(ValueError):
    """Raised when an envelope violates the schema."""


def make_actor(component: str, name: str, call_id: str | None = None) -> dict[str, Any]:
    return {"component": Component(component).value, "name": name, "call_id": call_id}


def make_event(
    *,
    run_id: str,
    seq: int,
    event_type: str,
    parent_event_hash: str,
    payload: Any,
    actor: Mapping[str, Any],
    causal_refs: Iterable[str] = (),
    fork_origin: Mapping[str, Any] | None = None,
    side_effect_class: str | None = None,
    schema_version: str = SCHEMA_VERSION,
) -> dict[str, Any]:
    """Build a hashed envelope (without obs)."""
    etype = EventType(event_type).value
    if etype in TOOL_EVENT_TYPES:
        if side_effect_class is None:
            raise EventValidationError(f"{etype} requires side_effect_class")
        side_effect_class = Effect(side_effect_class).value
    elif side_effect_class is not None:
        raise EventValidationError(f"side_effect_class must be null on {etype}")
    if fork_origin is not None:
        if etype != EventType.RUN_START.value:
            raise EventValidationError("fork_origin is only allowed on RUN_START")
        if set(fork_origin) != FORK_ORIGIN_FIELDS:
            raise EventValidationError(f"fork_origin must have fields {sorted(FORK_ORIGIN_FIELDS)}")
    envelope: dict[str, Any] = {
        "schema_version": schema_version,
        "event_id": f"{run_id}/{seq}",
        "run_id": run_id,
        "seq": seq,
        "event_type": etype,
        "parent_event_hash": parent_event_hash,
        "causal_refs": sorted(causal_refs),
        "fork_origin": dict(fork_origin) if fork_origin is not None else None,
        "actor": dict(actor),
        "side_effect_class": side_effect_class,
        "payload_digest": payload_digest(payload),
        "payload": payload,
    }
    envelope["event_hash"] = event_hash(envelope)
    return envelope


def attach_obs(
    envelope: dict[str, Any],
    prev_obs_hash: str,
    *,
    wall_clock_ns: int,
    monotonic_ns: int,
    duration_ns: int = 0,
    info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach observational metadata and its chained obs_hash (not part of event_hash).

    Values beyond +/-(2**53 - 1), such as epoch nanoseconds, are written as {"$int": ...}.
    """
    obs: dict[str, Any] = {
        "wall_clock_ns": encode_int(wall_clock_ns),
        "monotonic_ns": encode_int(monotonic_ns),
        "duration_ns": encode_int(duration_ns),
    }
    if info:
        obs["info"] = dict(info)
    obs["obs_hash"] = obs_hash(envelope["event_hash"], obs, prev_obs_hash)
    envelope["obs"] = obs
    return envelope


def is_redacted(payload: Any) -> bool:
    return isinstance(payload, dict) and payload == REDACTED


#: Actor-name suffix of compensation calls emitted by the runtime at the end of a fork.
COMPENSATION_SUFFIX = "#compensate"


def is_system_event(envelope: Mapping[str, Any]) -> bool:
    """Events the runtime emits on its own, not in response to agent code.

    A fork's RUN_START, FAULT_INJECTED, staleness-check STATE_SNAPSHOTs and compensation calls.
    Replaying a lineage copies them (they are verified like any other event) instead of
    expecting agent code to produce them.
    """
    etype = envelope.get("event_type")
    if etype == EventType.RUN_START.value:
        return envelope.get("fork_origin") is not None
    if etype == EventType.FAULT_INJECTED.value:
        return True
    payload = envelope.get("payload")
    if etype == EventType.STATE_SNAPSHOT.value:
        return isinstance(payload, dict) and "check" in payload
    actor = envelope.get("actor") or {}
    return str(actor.get("name", "")).endswith(COMPENSATION_SUFFIX)


def content_key(envelope: Mapping[str, Any]) -> tuple[Any, ...]:
    """Identity of an event independent of its position (seq, links, call_id)."""
    actor = envelope.get("actor") or {}
    return (
        envelope.get("event_type"),
        actor.get("component"),
        actor.get("name"),
        envelope.get("side_effect_class"),
        envelope.get("payload_digest"),
    )

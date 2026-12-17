"""Classifier rules evaluated on synthetic traces (every reason, and the rule order)."""

from __future__ import annotations

from typing import Any

import pytest

from merkletape.core.certificate import (
    REASON_VALUES,
    ClassifierContext,
    DivergenceReason,
    GuardDetection,
    ReplayCertificate,
    classify,
    field_diffs,
    pre_replay_divergence,
)
from merkletape.core.events import make_actor, make_event
from merkletape.core.hashing import ZERO_DIGEST

RUN = "r_00000000000000c1"


def chain(specs: list[tuple[str, Any, dict[str, Any], str | None]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for seq, (etype, payload, actor, sec) in enumerate(specs):
        out.append(make_event(run_id=RUN, seq=seq, event_type=etype,
                              parent_event_hash=out[-1]["event_hash"] if out else ZERO_DIGEST,
                              payload=payload, actor=actor, side_effect_class=sec))
    return out


START = ("RUN_START", {"mode": "RECORD"}, make_actor("runtime", "run"), None)
END = ("RUN_END", {"status": "success"}, make_actor("runtime", "run"), None)


def call(tool: str, args: dict[str, Any], cid: str, **extra: Any) -> tuple[Any, ...]:
    payload = {"tool": tool, "args": args, "tool_schema_digest": "sha256:" + "a" * 64, **extra}
    return ("TOOL_CALL", payload, make_actor("tool", tool, cid), "READ_ONLY")


def llm_req(content: str, **params: Any) -> tuple[Any, ...]:
    return ("LLM_REQUEST", {"model": "m", "params": {"temperature_ppm": 0, **params},
                            "messages": [{"role": "user", "content": content}]},
            make_actor("llm", "p:m", "c_0001"), None)


def test_eleven_reasons() -> None:
    assert len(DivergenceReason) == 11 == len(REASON_VALUES)
    assert [r.value for r in DivergenceReason] == [
        "TAMPERED_TRACE", "SCHEMA_VERSION_MISMATCH", "SDK_DRIFT", "UNRECORDED_NONDETERMINISM",
        "ORDERING_DIVERGENCE", "NON_DETERMINISTIC_TOOL_ARGS", "NON_DETERMINISTIC_LLM_REQUEST",
        "STALE_EXTERNAL_STATE", "UNRECORDED_SIDE_EFFECT", "MISSING_EVENT", "UNKNOWN",
    ]


def test_identical_is_match() -> None:
    rec = chain([START, llm_req("hi"), END])
    assert classify(rec, chain([START, llm_req("hi"), END])) is None


def test_ordering_divergence_in_parallel_group() -> None:
    rec = chain([START, call("a", {"q": 1}, "c_0001"), call("b", {"q": 2}, "c_0002"), END])
    act = chain([START, call("b", {"q": 2}, "c_0001"), call("a", {"q": 1}, "c_0002"), END])
    div = classify(rec, act)
    assert div is not None
    assert (div["first_divergent_seq"], div["divergence_reason"]) == (1, "ORDERING_DIVERGENCE")
    assert div["matched_prefix_hash"] == rec[0]["event_hash"]


def test_sdk_drift_needs_package_change_for_structural_request_diff() -> None:
    rec = chain([START, llm_req("hi"), END])
    act = chain([START, llm_req("hi", response_format="json"), END])
    plain = classify(rec, act)
    assert plain is not None and plain["divergence_reason"] == "NON_DETERMINISTIC_LLM_REQUEST"
    ctx = ClassifierContext({"openai": "1.0.0"}, {"openai": "2.0.0"})
    drift = classify(rec, act, ctx)
    assert drift is not None and drift["divergence_reason"] == "SDK_DRIFT"
    assert drift["field_diffs"][0]["pointer"] == "/payload/params/response_format"
    assert drift["field_diffs"][0]["expected_digest"] is None


def test_value_diff_is_not_sdk_drift_even_with_package_change() -> None:
    rec = chain([START, llm_req("hi"), END])
    act = chain([START, llm_req("hello"), END])
    ctx = ClassifierContext({"openai": "1.0.0"}, {"openai": "2.0.0"})
    div = classify(rec, act, ctx)
    assert div is not None and div["divergence_reason"] == "NON_DETERMINISTIC_LLM_REQUEST"


def test_guard_detection_turns_location_into_contributing() -> None:
    rec = chain([START, call("t", {"id": "x"}, "c_0001"), END])
    act = chain([START, call("t", {"id": "y"}, "c_0001"), END])
    assert classify(rec, act)["divergence_reason"] == "NON_DETERMINISTIC_TOOL_ARGS"  # type: ignore[index]
    div = classify(rec, act, ClassifierContext(detections=[GuardDetection(1, "uuid.uuid4")]))
    assert div is not None
    assert div["divergence_reason"] == "UNRECORDED_NONDETERMINISM"
    assert div["contributing"] == ["NON_DETERMINISTIC_TOOL_ARGS"]
    # A detection after the divergence point does not count.
    late = classify(rec, act, ClassifierContext(detections=[GuardDetection(2, "time.time")]))
    assert late is not None and late["divergence_reason"] == "NON_DETERMINISTIC_TOOL_ARGS"


def test_extra_clock_read_is_unrecorded_nondeterminism() -> None:
    clock = ("CLOCK_READ", {"source": "wall", "value_ns": 5}, make_actor("runtime", "clock.wall"),
             None)
    rec = chain([START, llm_req("hi"), END])
    act = chain([START, clock])
    div = classify(rec, act)
    assert div is not None and div["divergence_reason"] == "UNRECORDED_NONDETERMINISM"


def test_stale_external_state() -> None:
    before = {"probe": "p", "scope": "crm", "digest": "sha256:" + "1" * 64}
    rec = chain([START, call("t", {"id": 1}, "c_0001", state_before=before), END])
    stale = {**before, "digest": "sha256:" + "2" * 64}
    act = chain([START, call("t", {"id": 1}, "c_0001", state_before=stale), END])
    div = classify(rec, act)
    assert div is not None and div["divergence_reason"] == "STALE_EXTERNAL_STATE"
    assert div["field_diffs"][0]["pointer"] == "/payload/state_before/digest"


def test_unrecorded_side_effect_and_missing_event() -> None:
    rec = chain([START, llm_req("hi"), END])
    extra = chain([START, llm_req("hi"), call("send_email", {}, "c_0002")])
    div = classify(rec, extra)
    assert div is not None and div["divergence_reason"] == "UNRECORDED_SIDE_EFFECT"
    short = chain([START, END])
    div = classify(rec, short)
    assert div is not None and div["divergence_reason"] == "MISSING_EVENT"
    assert div["first_divergent_seq"] == 1
    assert classify(rec, rec[:2])["divergence_reason"] == "MISSING_EVENT"  # type: ignore[index]
    longer = chain([START, llm_req("hi"), END, call("x", {}, "c_0003")])
    assert classify(rec, longer)["divergence_reason"] == "UNRECORDED_SIDE_EFFECT"  # type: ignore[index]


def test_pre_replay_reasons() -> None:
    rec = chain([START, llm_req("hi"), END])
    div = pre_replay_divergence(DivergenceReason.TAMPERED_TRACE, 1, rec)
    assert div["expected_hash"] == rec[1]["event_hash"] and div["actual_hash"] is None
    div = pre_replay_divergence(DivergenceReason.SCHEMA_VERSION_MISMATCH, None, rec)
    assert div["first_divergent_seq"] == 0


def test_field_diffs_pointer_escaping() -> None:
    a = {"payload": {"a/b": 1, "t~x": [1, 2]}}
    b = {"payload": {"a/b": 2, "t~x": [1, 3]}}
    assert [d["pointer"] for d in field_diffs(a, b)] == ["/payload/a~1b", "/payload/t~0x/1"]


def test_match_cannot_be_constructed_without_full_hash_equality() -> None:
    rec = chain([START, END])
    manifest = {"run_id": RUN, "root_hash": "sha256:" + "f" * 64, "key_id": None,
                "event_count": 2}
    with pytest.raises(ValueError, match="MATCH"):
        ReplayCertificate.issue(manifest=manifest, recorded=rec, actual=rec,
                                environment_fingerprint={})
    ok = ReplayCertificate.issue(manifest={**manifest, "root_hash": rec[-1]["event_hash"]},
                                 recorded=rec, actual=rec, environment_fingerprint={})
    assert ok.data["verdict"] == "MATCH"

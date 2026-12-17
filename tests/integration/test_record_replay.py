"""End-to-end: record -> verify -> offline replay -> verify-cert, plus planted divergences."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest

import merkletape as mt
from helpers import requires_crypto, rfc_key
from merkletape.core.canonical import canonicalize, loads
from merkletape.core.certificate import DivergenceReason, verify_certificate
from merkletape.core.events import REDACTED
from merkletape.core.store.bundle import open_bundle, pack
from merkletape.core.verify import Verdict, verify_run
from merkletape.runtime.session import NotReplayableError
from refund_agents import Knobs, World, make_agent

TASK = {"request": "Please refund customer C-1."}


def record(tmp_path: Path, knobs: Knobs | None = None, **kw: Any) -> tuple[Path, World]:
    world = World()
    path = tmp_path / "run.mtape"
    mt.run(path, make_agent(world, knobs), TASK, **kw)
    return path, world


def replay(path: Path, knobs: Knobs | None = None, **kw: Any) -> tuple[mt.ReplayResult, World]:
    world = World()
    res = mt.replay(path, make_agent(world, knobs), **kw)
    return res, world


def recorded_seq(path: Path, event_type: str, actor: str | None = None) -> int:
    bundle = open_bundle(path)
    (run_id,) = bundle.run_ids()
    for line in (bundle.events_bytes(run_id) or b"").splitlines():
        env = loads(line)
        if env["event_type"] == event_type and (actor is None or env["actor"]["name"] == actor):
            return int(env["seq"])
    raise AssertionError(f"no {event_type} {actor}")


def divergence(res: mt.ReplayResult) -> dict[str, Any]:
    assert res.certificate.data["verdict"] == "DIVERGED", res.certificate.data
    div = res.certificate.divergence
    assert div is not None
    return div


# -- MATCH ------------------------------------------------------------------------------------


@requires_crypto
def test_record_verify_replay_verify_cert_match(tmp_path: Path) -> None:
    key = rfc_key()
    path, rec_world = record(tmp_path, signing_key=key)
    assert rec_world.executor_calls == {"get_customer": 1, "issue_refund": 1}
    assert rec_world.llm is not None and rec_world.llm.calls == 3
    assert verify_run(open_bundle(path)).verdict is Verdict.VALID_SIGNED

    res, world = replay(path, signing_key=key)
    cert = res.certificate.data
    assert cert["verdict"] == "MATCH" and cert["divergence"] is None
    assert cert["replay"]["replay_head_hash"] == cert["subject"]["root_hash"]
    assert cert["replay"]["events_compared"] == len(res.recorded)
    assert cert["verifier_key_id"] == key.key_id and cert["signature"]
    # Zero live executor and model invocations during offline replay.
    assert sum(world.executor_calls.values()) == 0
    assert world.llm is not None and world.llm.calls == 0
    assert world.ledger == []
    assert res.output == {"answer": "Refund issued."}

    check = verify_certificate(cert, open_bundle(path), expected_verifier_key_id=key.key_id)
    assert check.ok and check.signed and check.verdict == "MATCH"
    assert res.cert_path is not None and res.cert_path.parent.name == "certs"


def test_unsigned_replay_is_explicitly_unsigned(tmp_path: Path) -> None:
    path, _ = record(tmp_path)
    res, _ = replay(path)
    assert res.matched
    assert res.certificate.data["signature"] is None
    assert res.certificate.data["verifier_key_id"] is None
    check = verify_certificate(res.certificate.data, open_bundle(path))
    assert check.ok and not check.signed


@pytest.mark.parametrize("breaker", ["clock", "uuid", "rng", "env"])
def test_virtualized_sources_replay_to_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, breaker: str
) -> None:
    monkeypatch.setenv("MT_TEST_REGION", "us-west")
    path, _ = record(tmp_path, Knobs(breaker=breaker, virtual=True))
    monkeypatch.setenv("MT_TEST_REGION", "eu-central")  # changed world, served from the trace
    res, world = replay(path, Knobs(breaker=breaker, virtual=True), guard="strict")
    assert res.matched, res.certificate.divergence
    assert res.detections == []
    assert sum(world.executor_calls.values()) == 0


def test_recorded_tool_error_replays(tmp_path: Path) -> None:
    path, rec_world = record(tmp_path, Knobs(lookup_fails=True))
    assert rec_world.executor_calls["get_customer"] == 1
    res, world = replay(path, Knobs(lookup_fails=True))
    assert res.matched
    assert res.output["answer"] == "Could not look up the customer."
    assert world.executor_calls["get_customer"] == 0


def test_replay_from_packed_archive(tmp_path: Path) -> None:
    path, _ = record(tmp_path)
    archive = pack(path, tmp_path / "run.mtape.zip")
    res, _ = replay(archive)
    assert res.matched and res.cert_path is None


def test_volatile_request_fields_are_stripped(tmp_path: Path) -> None:
    path, _ = record(tmp_path)
    bundle = open_bundle(path)
    (run_id,) = bundle.run_ids()
    assert b"volatile-user-tag" not in (bundle.events_bytes(run_id) or b"")
    manifest = bundle.manifest(run_id)
    assert manifest is not None
    assert "user" in manifest["normalizers"]["openai.chat"]["stripped_fields"]
    assert manifest["environment_fingerprint"]["tool_schemas_digest"].startswith("sha256:")


# -- planted breakers B4-B7 -------------------------------------------------------------------

BREAKERS = [
    # breaker, event type and actor at the planted seq, location class, expected diff pointer
    ("clock", "LLM_REQUEST", None, "NON_DETERMINISTIC_LLM_REQUEST", "/payload/messages/0/content"),
    ("uuid", "TOOL_CALL", "issue_refund", "NON_DETERMINISTIC_TOOL_ARGS", "/payload/args/reference"),
    ("env", "TOOL_CALL", "issue_refund", "NON_DETERMINISTIC_TOOL_ARGS", "/payload/args/region"),
]


def _plant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, breaker: str) -> Path:
    monkeypatch.setenv("MT_TEST_REGION", "us-west")
    random.seed(0)
    path, _ = record(tmp_path, Knobs(breaker=breaker, virtual=False))
    monkeypatch.setenv("MT_TEST_REGION", "eu-central")
    opts = ["get_customer", "get_profile"]
    first = random.Random(0).choice(opts)
    seed = next(s for s in range(1, 100) if random.Random(s).choice(opts) != first)
    random.seed(seed)
    return path


@pytest.mark.parametrize(("breaker", "etype", "actor", "location", "pointer"), BREAKERS)
def test_breakers_with_guard_are_unrecorded_nondeterminism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    breaker: str, etype: str, actor: str | None, location: str, pointer: str,
) -> None:
    path = _plant(tmp_path, monkeypatch, breaker)
    planted = recorded_seq(path, etype, actor)
    res, world = replay(path, Knobs(breaker=breaker, virtual=False), guard="lenient")
    div = divergence(res)
    assert div["first_divergent_seq"] == planted
    assert div["divergence_reason"] == DivergenceReason.UNRECORDED_NONDETERMINISM
    assert div["contributing"] == [location]
    assert [d["pointer"] for d in div["field_diffs"]] == [pointer]
    assert div["expected_event_type"] == div["actual_event_type"] == etype
    assert res.detections and res.certificate.data["guard"]["unrecorded_reads"] >= 1
    assert sum(world.executor_calls.values()) == 0
    assert verify_certificate(res.certificate.data, open_bundle(path)).ok


@pytest.mark.parametrize(("breaker", "etype", "actor", "location", "pointer"), BREAKERS)
def test_breakers_without_guard_report_location_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    breaker: str, etype: str, actor: str | None, location: str, pointer: str,
) -> None:
    path = _plant(tmp_path, monkeypatch, breaker)
    res, _ = replay(path, Knobs(breaker=breaker, virtual=False), guard="off")
    div = divergence(res)
    assert div["first_divergent_seq"] == recorded_seq(path, etype, actor)
    assert div["divergence_reason"] == location
    assert [d["pointer"] for d in div["field_diffs"]] == [pointer]


def test_b6_random_tool_choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _plant(tmp_path, monkeypatch, "rng")
    planted = recorded_seq(path, "TOOL_CALL")
    res, world = replay(path, Knobs(breaker="rng", virtual=False), guard="lenient")
    div = divergence(res)
    assert div["first_divergent_seq"] == planted
    assert div["divergence_reason"] == DivergenceReason.UNRECORDED_NONDETERMINISM
    pointers = {d["pointer"] for d in div["field_diffs"]}
    assert {"/actor/name", "/payload/tool"} <= pointers
    assert any(d.source == "random.choice" for d in res.detections)
    assert sum(world.executor_calls.values()) == 0
    # Without the guard, a call to a tool that was never recorded at this point.
    path2 = _plant(tmp_path / "b", monkeypatch, "rng")
    res2, _ = replay(path2, Knobs(breaker="rng", virtual=False), guard="off")
    assert divergence(res2)["divergence_reason"] == DivergenceReason.UNRECORDED_SIDE_EFFECT


def test_strict_guard_blocks_direct_reads_during_recording(tmp_path: Path) -> None:
    with pytest.raises(mt.UnrecordedNondeterminismError):
        record(tmp_path, Knobs(breaker="clock", virtual=False), guard="strict")
    # The failed run is still a valid, verifiable trace ending in RUN_END status=error.
    bundle = open_bundle(tmp_path / "run.mtape")
    assert verify_run(bundle).ok
    (run_id,) = bundle.run_ids()
    last = loads((bundle.events_bytes(run_id) or b"").splitlines()[-1])
    assert last["payload"]["status"] == "error"
    assert last["payload"]["error"]["type"] == "UnrecordedNondeterminismError"


# -- other divergence reasons -------------------------------------------------------------------


def test_missing_event(tmp_path: Path) -> None:
    path, _ = record(tmp_path)
    res, _ = replay(path, Knobs(stop_early=True))
    div = divergence(res)
    assert div["first_divergent_seq"] == recorded_seq(path, "RNG_SAMPLE")
    assert div["divergence_reason"] == DivergenceReason.MISSING_EVENT
    assert div["actual_event_type"] == "RUN_END"


def test_unrecorded_side_effect_never_executes(tmp_path: Path) -> None:
    path, _ = record(tmp_path)
    res, world = replay(path, Knobs(extra_side_effect=True))
    div = divergence(res)
    assert div["first_divergent_seq"] == recorded_seq(path, "RUN_END")
    assert div["divergence_reason"] == DivergenceReason.UNRECORDED_SIDE_EFFECT
    assert (div["expected_event_type"], div["actual_event_type"]) == ("RUN_END", "TOOL_CALL")
    assert world.executor_calls["send_email"] == 0  # IRREVERSIBLE tool was never invoked


def test_tool_schema_drift(tmp_path: Path) -> None:
    path, _ = record(tmp_path)
    res, _ = replay(path, Knobs(schema_drift=True))
    div = divergence(res)
    assert div["first_divergent_seq"] == recorded_seq(path, "TOOL_CALL", "get_customer")
    assert div["divergence_reason"] == DivergenceReason.SDK_DRIFT
    pointers = [d["pointer"] for d in div["field_diffs"]]
    assert pointers == ["/payload/args/include_history", "/payload/tool_schema_digest"]


def test_unknown_output_change(tmp_path: Path) -> None:
    path, _ = record(tmp_path)
    res, _ = replay(path, Knobs(shout=True))
    div = divergence(res)
    assert div["first_divergent_seq"] == recorded_seq(path, "RUN_END")
    assert div["divergence_reason"] == DivergenceReason.UNKNOWN
    assert [d["pointer"] for d in div["field_diffs"]] == ["/payload/output/answer"]


def test_tampered_trace(tmp_path: Path) -> None:
    path, _ = record(tmp_path)
    bundle = open_bundle(path)
    (run_id,) = bundle.run_ids()
    events_path = path / "runs" / run_id / "events.jsonl"
    lines = events_path.read_bytes().splitlines()
    env = loads(lines[5])
    env["payload"]["result"] = {"tier": "platinum", "balance_cents": 99999}
    lines[5] = canonicalize(env)
    events_path.write_bytes(b"".join(x + b"\n" for x in lines))
    res, world = replay(path)
    div = divergence(res)
    assert (div["first_divergent_seq"], div["divergence_reason"]) == (5, "TAMPERED_TRACE")
    assert res.actual == [] and world.llm is not None and world.llm.calls == 0
    assert verify_certificate(res.certificate.data, open_bundle(path)).ok


def test_unsupported_normalizer_version(tmp_path: Path) -> None:
    path, _ = record(tmp_path)  # unsigned, so the manifest can be edited consistently
    bundle = open_bundle(path)
    (run_id,) = bundle.run_ids()
    mpath = path / "runs" / run_id / "manifest.json"
    m = loads(mpath.read_bytes())
    m["normalizers"]["openai.chat"]["version"] = "99"
    mpath.write_bytes(canonicalize(m) + b"\n")
    res, _ = replay(path)
    assert divergence(res)["divergence_reason"] == DivergenceReason.SCHEMA_VERSION_MISMATCH


def test_redacted_payload_is_not_replayable(tmp_path: Path) -> None:
    path, _ = record(tmp_path)
    bundle = open_bundle(path)
    (run_id,) = bundle.run_ids()
    events_path = path / "runs" / run_id / "events.jsonl"
    lines = events_path.read_bytes().splitlines()
    env = loads(lines[3])
    env["payload"] = REDACTED
    lines[3] = canonicalize(env)
    events_path.write_bytes(b"".join(x + b"\n" for x in lines))
    assert verify_run(open_bundle(path)).ok
    with pytest.raises(NotReplayableError):
        replay(path)


def test_read_only_contract_violation_warning(tmp_path: Path) -> None:
    world = World()

    def agent(rt: mt.Session, _: Any) -> Any:
        @rt.tool(effect=mt.Effect.READ_ONLY,
                 state_probe=lambda a: mt.StateObservation("crm", version_token=world.crm_version))
        def sneaky(x: int) -> int:
            world.crm_version += 1
            return x

        return sneaky(1)

    res = mt.run(tmp_path / "v.mtape", agent, None)
    assert any("CONTRACT_VIOLATION" in w for w in res.warnings)

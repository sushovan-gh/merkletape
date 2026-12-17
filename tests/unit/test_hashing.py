import hashlib
import json
from pathlib import Path

import pytest

from helpers import RFC8032_PUBLIC, RFC8032_SEED, RFC8032_SIG_EMPTY, requires_crypto
from merkletape.core import signing
from merkletape.core.canonical import CanonicalizationError, canonicalize
from merkletape.core.events import EventValidationError, attach_obs, make_actor, make_event
from merkletape.core.hashing import (
    ZERO_DIGEST,
    canonical_header,
    event_hash,
    manifest_signing_input,
    obs_hash,
    payload_digest,
    state_digest,
)
from merkletape.core.manifest import sign_manifest

VEC = json.loads((Path(__file__).parent.parent / "vectors" / "hash_vectors.json").read_text())


def _sha(*parts: bytes) -> str:
    return "sha256:" + hashlib.sha256(b"".join(parts)).hexdigest()


@pytest.mark.parametrize("case", VEC["payload_digests"])
def test_golden_payload_digests(case: dict) -> None:
    assert payload_digest(case["payload"]) == case["digest"]
    # Independent derivation of the formula.
    assert case["digest"] == _sha(b"MT/v0/payload\x00", canonicalize(case["payload"]))


@pytest.mark.parametrize("idx", [0, 1])
def test_golden_event_hashes(idx: int) -> None:
    env = VEC["events"][idx]["envelope"]
    header = VEC["events"][idx]["canonical_header"].encode()
    assert canonical_header(env) == header
    assert event_hash(env) == env["event_hash"]
    expected = _sha(
        b"MT/v0/event\x00",
        header,
        bytes.fromhex(env["parent_event_hash"][7:]),
        bytes.fromhex(env["payload_digest"][7:]),
    )
    assert env["event_hash"] == expected
    # The header excludes payload, links, the output hash and observations.
    for excluded in ("payload", "payload_digest", "parent_event_hash", "event_hash", "obs"):
        assert f'"{excluded}"' not in header.decode()


def test_golden_obs_chain() -> None:
    e0, e1 = (VEC["events"][i]["envelope"] for i in (0, 1))
    assert obs_hash(e0["event_hash"], e0["obs"], ZERO_DIGEST) == e0["obs"]["obs_hash"]
    body = {k: v for k, v in e1["obs"].items() if k != "obs_hash"}
    expected = _sha(
        b"MT/v0/obs\x00",
        bytes.fromhex(e1["event_hash"][7:]),
        canonicalize(body),
        bytes.fromhex(e0["obs"]["obs_hash"][7:]),
    )
    assert e1["obs"]["obs_hash"] == expected
    # Epoch nanoseconds exceed 2**53 - 1 and are therefore $int-tagged.
    assert e0["obs"]["wall_clock_ns"] == {"$int": "1797537362000000000"}


def test_timing_never_changes_event_hash() -> None:
    env = make_event(run_id="r_1", seq=0, event_type="RUN_START", parent_event_hash=ZERO_DIGEST,
                     payload={}, actor=make_actor("runtime", "run"))
    h = env["event_hash"]
    attach_obs(env, ZERO_DIGEST, wall_clock_ns=1, monotonic_ns=2, duration_ns=3)
    assert event_hash(env) == h
    env["obs"]["duration_ns"] = 999
    assert event_hash(env) == h


def test_event_id_is_deterministic() -> None:
    env = make_event(run_id="r_ab", seq=7, event_type="CLOCK_READ", parent_event_hash=ZERO_DIGEST,
                     payload={"source": "wall", "value_ns": 1}, actor=make_actor("runtime", "c"))
    assert env["event_id"] == "r_ab/7"


def test_header_floats_rejected_payload_floats_allowed() -> None:
    ok = make_event(run_id="r_1", seq=0, event_type="RUN_START", parent_event_hash=ZERO_DIGEST,
                    payload={"temperature": 0.7}, actor=make_actor("runtime", "run"))
    assert ok["event_hash"].startswith("sha256:")
    with pytest.raises(CanonicalizationError, match="float"):
        make_event(run_id="r_1", seq=0, event_type="RUN_START", parent_event_hash=ZERO_DIGEST,
                   payload={}, actor={"component": "runtime", "name": "run", "call_id": 1.5})


def test_side_effect_class_rules() -> None:
    with pytest.raises(EventValidationError):
        make_event(run_id="r_1", seq=1, event_type="TOOL_CALL", parent_event_hash=ZERO_DIGEST,
                   payload={}, actor=make_actor("tool", "t", "c_0001"))
    with pytest.raises(EventValidationError):
        make_event(run_id="r_1", seq=1, event_type="CLOCK_READ", parent_event_hash=ZERO_DIGEST,
                   payload={}, actor=make_actor("runtime", "c"), side_effect_class="READ_ONLY")


def test_fork_origin_is_committed_in_the_hash() -> None:
    fo = {"source_run_id": "r_src", "source_event_hash": "sha256:" + "1" * 64, "source_seq": 4,
          "intervention_digest": "sha256:" + "2" * 64}
    a = make_event(run_id="r_f", seq=5, event_type="RUN_START",
                   parent_event_hash=fo["source_event_hash"], payload={},
                   actor=make_actor("runtime", "run"), fork_origin=fo)
    b = make_event(run_id="r_f", seq=5, event_type="RUN_START",
                   parent_event_hash=fo["source_event_hash"], payload={},
                   actor=make_actor("runtime", "run"),
                   fork_origin={**fo, "intervention_digest": "sha256:" + "3" * 64})
    assert a["event_hash"] != b["event_hash"]
    with pytest.raises(EventValidationError):
        make_event(run_id="r_f", seq=6, event_type="TOOL_CALL", parent_event_hash=a["event_hash"],
                   payload={}, actor=make_actor("tool", "t", "c"), side_effect_class="READ_ONLY",
                   fork_origin=fo)


def test_state_digest_prefers_version_token() -> None:
    a = state_digest("crm/C-1", version_token="v7")
    assert a == _sha(b"MT/v0/state\x00", canonicalize({"scope": "crm/C-1", "version_token": "v7"}))
    assert state_digest("crm/C-1", content={"x": 1}) != a


@requires_crypto
def test_rfc8032_test1_vector() -> None:
    key = signing.from_seed(RFC8032_SEED)
    assert key.public_raw == RFC8032_PUBLIC
    assert signing.b64u_decode(key.sign(b"")) == RFC8032_SIG_EMPTY
    assert signing.verify_signature(key.public_key_b64, b"", key.sign(b""))


@requires_crypto
def test_golden_manifest_signature() -> None:
    key = signing.from_seed(bytes.fromhex(VEC["signing_seed_hex"]))
    signed = sign_manifest(VEC["manifest_unsigned"], key)
    assert signed == VEC["manifest_signed"]  # Ed25519 is deterministic
    assert signed["key_id"] == signing.key_id_for(key.public_raw)
    assert signed["key_id"] == "ed25519:" + hashlib.sha256(key.public_raw).hexdigest()[:16]
    msg = manifest_signing_input(signed)
    assert msg.startswith(b"MT/v0/manifest\x00")
    assert b'"signature"' not in msg
    assert signing.verify_signature(signed["public_key"], msg, signed["signature"])


def test_unsigned_manifest_is_explicit() -> None:
    m = VEC["manifest_unsigned"]
    assert m["signature"] is None and m["key_id"] is None and m["public_key"] is None

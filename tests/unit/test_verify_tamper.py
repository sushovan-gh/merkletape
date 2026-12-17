"""Every tamper case must be detected, with the correct reason and seq."""

import shutil
from pathlib import Path

import pytest

from helpers import (
    SAMPLE_RUN_ID,
    build_sample_run,
    edit_event,
    edit_manifest,
    events_file,
    read_lines,
    rechain,
    requires_crypto,
    rfc_key,
    write_lines,
)
from merkletape.core import signing
from merkletape.core import verify as verify_mod
from merkletape.core.canonical import canonicalize, loads
from merkletape.core.events import REDACTED
from merkletape.core.hashing import event_hash, manifest_signing_input, payload_digest
from merkletape.core.manifest import build_manifest, environment_fingerprint, sign_manifest
from merkletape.core.store.bundle import DirBundle, open_bundle
from merkletape.core.verify import InvalidReason, Verdict, verify_run

pytestmark = requires_crypto


@pytest.fixture
def signed(tmp_path: Path) -> DirBundle:
    bundle, _ = build_sample_run(tmp_path / "run.mtape", key=rfc_key())
    return bundle


def check(bundle: DirBundle, reason: InvalidReason, seq: int | None, **kw: object) -> None:
    res = verify_run(open_bundle(bundle.path), SAMPLE_RUN_ID, **kw)  # type: ignore[arg-type]
    assert res.verdict is Verdict.INVALID, res
    assert (res.reason, res.seq) == (reason, seq), res


def _forge_manifest(bundle: DirBundle, envs: list[dict], key: signing.SigningKey | None) -> None:
    old = loads((bundle.path / "runs" / SAMPLE_RUN_ID / "manifest.json").read_bytes())
    m = build_manifest(run_id=SAMPLE_RUN_ID, events=envs,
                       environment_fingerprint=old["environment_fingerprint"],
                       effect_policy_digest=old["effect_policy_digest"])
    if key is not None:
        m = sign_manifest(m, key)
    bundle.write_manifest(SAMPLE_RUN_ID, m)


def test_untampered_signed_and_unsigned(tmp_path: Path, signed: DirBundle) -> None:
    res = verify_run(signed, SAMPLE_RUN_ID)
    assert res.verdict is Verdict.VALID_SIGNED and res.event_count == 7
    assert res.key_id == rfc_key().key_id
    unsigned, manifest = build_sample_run(tmp_path / "u.mtape")
    assert manifest["signature"] is None
    assert verify_run(unsigned, SAMPLE_RUN_ID).verdict is Verdict.VALID_UNSIGNED


def test_payload_flip(signed: DirBundle) -> None:
    edit_event(signed, 4, lambda e: e["payload"]["result"].update(balance_cents=999999))
    check(signed, InvalidReason.PAYLOAD_DIGEST_MISMATCH, 4)


def test_payload_flip_with_recomputed_digest(signed: DirBundle) -> None:
    def fn(e: dict) -> None:
        e["payload"]["args"]["customer_id"] = "C-2"
        e["payload_digest"] = payload_digest(e["payload"])

    edit_event(signed, 3, fn)
    check(signed, InvalidReason.EVENT_HASH_MISMATCH, 3)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("side_effect_class", "IRREVERSIBLE"),
        ("causal_refs", []),
        ("actor", {"component": "tool", "name": "issue_refund", "call_id": "c_0002"}),
    ],
)
def test_header_flip(signed: DirBundle, field: str, value: object) -> None:
    edit_event(signed, 4, lambda e: e.__setitem__(field, value))
    check(signed, InvalidReason.EVENT_HASH_MISMATCH, 4)


def test_header_flip_with_recomputed_hash_breaks_next_link(signed: DirBundle) -> None:
    def fn(e: dict) -> None:
        e["side_effect_class"] = "IRREVERSIBLE"
        e["event_hash"] = event_hash(e)

    edit_event(signed, 3, fn)
    # obs_hash binds event_hash, so the observation chain catches it at the same seq.
    check(signed, InvalidReason.OBS_HASH_MISMATCH, 3)


def test_parent_hash_flip(signed: DirBundle) -> None:
    edit_event(signed, 2, lambda e: e.__setitem__("parent_event_hash", "sha256:" + "ab" * 32))
    check(signed, InvalidReason.PARENT_LINK_BROKEN, 2)


def test_timing_flip(signed: DirBundle) -> None:
    edit_event(signed, 2, lambda e: e["obs"].__setitem__("duration_ns", 1))
    check(signed, InvalidReason.OBS_HASH_MISMATCH, 2)


def test_timing_flip_with_rechained_obs(signed: DirBundle) -> None:
    envs = [loads(line) for line in read_lines(signed)]
    envs[2]["obs"]["duration_ns"] = 1
    write_lines(signed, [canonicalize(e) for e in rechain(envs)])
    check(signed, InvalidReason.MANIFEST_MISMATCH, 6)


def test_manifest_field_flip_breaks_signature(signed: DirBundle) -> None:
    edit_manifest(signed, lambda m: m["environment_fingerprint"].__setitem__("python", "2.7"))
    check(signed, InvalidReason.SIGNATURE_INVALID, None)


def test_manifest_count_flip(signed: DirBundle) -> None:
    edit_manifest(signed, lambda m: m.__setitem__("event_count", 8))
    check(signed, InvalidReason.MANIFEST_MISMATCH, 7)


def test_signature_swap(tmp_path: Path, signed: DirBundle) -> None:
    other, other_manifest = build_sample_run(tmp_path / "other.mtape", key=rfc_key(),
                                             run_id="r_00000000000000b2")
    edit_manifest(signed, lambda m: m.__setitem__("signature", other_manifest["signature"]))
    check(signed, InvalidReason.SIGNATURE_INVALID, None)


def test_signature_corrupted(signed: DirBundle) -> None:
    def fn(m: dict) -> None:
        sig = bytearray(signing.b64u_decode(m["signature"]))
        sig[0] ^= 1
        m["signature"] = signing.b64u_encode(bytes(sig))

    edit_manifest(signed, fn)
    check(signed, InvalidReason.SIGNATURE_INVALID, None)


def test_public_key_swap(signed: DirBundle) -> None:
    edit_manifest(signed, lambda m: m.__setitem__("public_key", signing.generate().public_key_b64))
    check(signed, InvalidReason.KEY_ID_MISMATCH, None)


def test_signature_stripped(signed: DirBundle) -> None:
    edit_manifest(signed, lambda m: m.__setitem__("signature", None))
    check(signed, InvalidReason.SIGNATURE_MISSING, None)


def test_full_downgrade_to_unsigned_needs_policy(signed: DirBundle) -> None:
    def fn(m: dict) -> None:
        m.update(signature=None, key_id=None, public_key=None)

    edit_manifest(signed, fn)
    assert verify_run(signed, SAMPLE_RUN_ID).verdict is Verdict.VALID_UNSIGNED
    check(signed, InvalidReason.SIGNATURE_REQUIRED, None, require_signed=True)
    check(signed, InvalidReason.UNTRUSTED_KEY, None, expected_key_id=rfc_key().key_id)


def test_full_forgery_resigned_with_attacker_key(signed: DirBundle) -> None:
    envs = [loads(line) for line in read_lines(signed)]
    envs[4]["payload"]["result"]["balance_cents"] = 10**6
    forged = rechain(envs)
    write_lines(signed, [canonicalize(e) for e in forged])
    attacker = signing.generate()
    _forge_manifest(signed, forged, attacker)
    res = verify_run(signed, SAMPLE_RUN_ID)
    assert res.verdict is Verdict.VALID_SIGNED and res.key_id == attacker.key_id
    check(signed, InvalidReason.UNTRUSTED_KEY, None, expected_key_id=rfc_key().key_id)


def test_full_forgery_reusing_original_signature(signed: DirBundle) -> None:
    sig = loads((signed.path / "runs" / SAMPLE_RUN_ID / "manifest.json").read_bytes())["signature"]
    envs = [loads(line) for line in read_lines(signed)]
    envs[1]["payload"]["model"] = "fake-2"
    forged = rechain(envs)
    write_lines(signed, [canonicalize(e) for e in forged])
    _forge_manifest(signed, forged, rfc_key())
    edit_manifest(signed, lambda m: m.__setitem__("signature", sig))
    check(signed, InvalidReason.SIGNATURE_INVALID, None)


def test_truncation_at_tail(signed: DirBundle) -> None:
    write_lines(signed, read_lines(signed)[:-1])
    check(signed, InvalidReason.MANIFEST_MISMATCH, 6)


def test_truncation_in_middle(signed: DirBundle) -> None:
    lines = read_lines(signed)
    write_lines(signed, lines[:3] + lines[4:])
    check(signed, InvalidReason.SEQ_GAP, 3)


def test_truncation_with_forged_unsigned_manifest(signed: DirBundle) -> None:
    lines = read_lines(signed)[:-2]
    write_lines(signed, lines)
    _forge_manifest(signed, [loads(x) for x in lines], None)
    # Without a signature the shortened run is self-consistent; policy catches the downgrade.
    assert verify_run(signed, SAMPLE_RUN_ID).verdict is Verdict.VALID_UNSIGNED
    check(signed, InvalidReason.SIGNATURE_REQUIRED, None, require_signed=True)


def test_torn_final_line(signed: DirBundle) -> None:
    path = events_file(signed)
    data = path.read_bytes()
    path.write_bytes(data[:-40])
    check(signed, InvalidReason.TORN_LINE, 6)


def test_appended_event(signed: DirBundle) -> None:
    lines = read_lines(signed)
    envs = rechain([loads(x) for x in lines] + [loads(lines[5])])
    envs[-1]["seq"] = 7
    envs[-1]["event_id"] = f"{SAMPLE_RUN_ID}/7"
    envs = rechain(envs)
    write_lines(signed, [canonicalize(e) for e in envs])
    check(signed, InvalidReason.MANIFEST_MISMATCH, 7)


@pytest.mark.parametrize(("a", "b"), [(2, 3), (0, 1), (5, 6)])
def test_reordering(signed: DirBundle, a: int, b: int) -> None:
    lines = read_lines(signed)
    lines[a], lines[b] = lines[b], lines[a]
    write_lines(signed, lines)
    res = verify_run(signed, SAMPLE_RUN_ID)
    assert res.verdict is Verdict.INVALID and res.seq == a
    assert res.reason in (InvalidReason.SEQ_GAP, InvalidReason.FIRST_EVENT_NOT_RUN_START)


def test_non_canonical_line(signed: DirBundle) -> None:
    lines = read_lines(signed)
    lines[2] = lines[2].replace(b'{"', b'{ "', 1)
    write_lines(signed, lines)
    check(signed, InvalidReason.NON_CANONICAL_ENCODING, 2)


def test_missing_manifest(signed: DirBundle) -> None:
    (signed.path / "runs" / SAMPLE_RUN_ID / "manifest.json").unlink()
    check(signed, InvalidReason.MISSING_MANIFEST, None)


def test_signature_present_but_library_missing(
    signed: DirBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verify_mod, "HAVE_CRYPTO", False)
    check(signed, InvalidReason.SIGNATURE_UNVERIFIABLE, None)


def _alnum_positions(line: bytes, step: int) -> list[int]:
    return [i for i in range(0, len(line), step) if chr(line[i]).isalnum()]


def _flip(ch: int) -> int:
    c = chr(ch)
    if c.isdigit():
        return ord("7" if c != "7" else "3")
    if c in "abcdef":
        return ord("0")
    return ord("q" if c != "q" else "z")


def test_every_sampled_byte_flip_is_caught_at_its_seq(tmp_path: Path, signed: DirBundle) -> None:
    pristine = tmp_path / "pristine.mtape"
    shutil.copytree(signed.path, pristine)
    lines = read_lines(signed)
    checked = 0
    for idx, line in enumerate(lines):
        for pos in _alnum_positions(line, 5):
            mutated = bytearray(line)
            mutated[pos] = _flip(mutated[pos])
            if bytes(mutated) == line:
                continue
            write_lines(signed, lines[:idx] + [bytes(mutated)] + lines[idx + 1:])
            res = verify_run(signed, SAMPLE_RUN_ID)
            assert res.verdict is Verdict.INVALID, (idx, pos)
            assert res.seq == idx, (idx, pos, res)
            checked += 1
    write_lines(signed, lines)
    assert verify_run(signed, SAMPLE_RUN_ID).verdict is Verdict.VALID_SIGNED
    assert checked > 500


def test_redacted_payload_still_verifies(signed: DirBundle) -> None:
    edit_event(signed, 4, lambda e: e.__setitem__("payload", REDACTED))
    res = verify_run(signed, SAMPLE_RUN_ID)
    assert res.verdict is Verdict.VALID_SIGNED and res.redacted_events == 1


def test_manifest_signing_input_excludes_signature(signed: DirBundle) -> None:
    m = loads((signed.path / "runs" / SAMPLE_RUN_ID / "manifest.json").read_bytes())
    assert signing.verify_signature(m["public_key"], manifest_signing_input(m), m["signature"])
    assert m["root_hash"] == loads(read_lines(signed)[-1])["event_hash"]
    assert environment_fingerprint()["merkletape"] == m["environment_fingerprint"]["merkletape"]

"""verify-cert rejects forged, edited or mismatched certificates."""

from __future__ import annotations

import copy
from pathlib import Path

import merkletape as mt
from helpers import requires_crypto, rfc_key
from merkletape.core.canonical import canonicalize, loads
from merkletape.core.certificate import CertProblem, verify_certificate
from merkletape.core.hashing import cert_signing_input
from merkletape.core.store.bundle import open_bundle
from refund_agents import Knobs, World, make_agent

TASK = {"request": "refund C-1"}


def _setup(tmp_path: Path, key: mt.keys.SigningKey | None) -> tuple[Path, dict, dict]:
    path = tmp_path / "run.mtape"
    mt.run(path, make_agent(World()), TASK, signing_key=key)
    match = mt.replay(path, make_agent(World()), signing_key=key).certificate.data
    diverged = mt.replay(path, make_agent(World(), Knobs(shout=True)), signing_key=key)
    return path, match, diverged.certificate.data


def problem(cert: dict, path: Path) -> CertProblem | None:
    return verify_certificate(cert, open_bundle(path)).problem


@requires_crypto
def test_signed_certificate_edits_break_signature(tmp_path: Path) -> None:
    path, match, diverged = _setup(tmp_path, rfc_key())
    assert verify_certificate(match, open_bundle(path)).ok
    assert verify_certificate(diverged, open_bundle(path)).ok
    forged = copy.deepcopy(diverged)
    forged["verdict"], forged["divergence"] = "MATCH", None
    assert problem(forged, path) is CertProblem.SIGNATURE_INVALID
    swapped = copy.deepcopy(match)
    swapped["verifier_public_key"] = mt.keys.generate().public_key_b64
    assert problem(swapped, path) is CertProblem.KEY_ID_MISMATCH
    stripped = copy.deepcopy(match)
    stripped["signature"] = None
    assert problem(stripped, path) is CertProblem.SIGNATURE_MISSING
    other = mt.keys.generate()
    assert verify_certificate(match, open_bundle(path),
                              expected_verifier_key_id=other.key_id).problem is (
        CertProblem.UNTRUSTED_VERIFIER)


@requires_crypto
def test_resigned_overclaim_is_inconsistent(tmp_path: Path) -> None:
    path, _, diverged = _setup(tmp_path, rfc_key())
    attacker = mt.keys.generate()
    forged = copy.deepcopy(diverged)
    forged.update(verdict="MATCH", divergence=None, verifier_key_id=attacker.key_id,
                  verifier_public_key=attacker.public_key_b64, signature=None)
    forged["signature"] = attacker.sign(cert_signing_input(forged))
    assert problem(forged, path) is CertProblem.INCONSISTENT_VERDICT


def test_unsigned_overclaims_and_misplaced_divergence(tmp_path: Path) -> None:
    path, match, diverged = _setup(tmp_path, None)
    assert verify_certificate(diverged, open_bundle(path)).ok
    forged = copy.deepcopy(diverged)
    forged["verdict"], forged["divergence"] = "MATCH", None
    assert problem(forged, path) is CertProblem.INCONSISTENT_VERDICT
    moved = copy.deepcopy(diverged)
    moved["divergence"]["first_divergent_seq"] -= 1
    assert problem(moved, path) is CertProblem.INCONSISTENT_VERDICT
    bogus = copy.deepcopy(diverged)
    bogus["divergence"]["divergence_reason"] = "COSMIC_RAYS"
    assert problem(bogus, path) is CertProblem.MALFORMED_CERT
    tampered_claim = copy.deepcopy(diverged)
    tampered_claim["divergence"]["divergence_reason"] = "TAMPERED_TRACE"
    assert problem(tampered_claim, path) is CertProblem.INCONSISTENT_VERDICT
    wrong_subject = copy.deepcopy(match)
    wrong_subject["subject"]["root_hash"] = "sha256:" + "0" * 64
    assert problem(wrong_subject, path) is CertProblem.SUBJECT_MISMATCH


def test_certificate_against_modified_bundle(tmp_path: Path) -> None:
    path, match, _ = _setup(tmp_path, None)
    bundle = open_bundle(path)
    (run_id,) = bundle.run_ids()
    events_path = path / "runs" / run_id / "events.jsonl"
    lines = events_path.read_bytes().splitlines()
    env = loads(lines[2])
    env["payload"]["model"] = "other"
    lines[2] = canonicalize(env)
    events_path.write_bytes(b"".join(x + b"\n" for x in lines))
    assert problem(match, path) is CertProblem.SUBJECT_INVALID
    other = tmp_path / "other"
    other.mkdir()
    path2, _, _ = _setup(other, None)
    assert problem(match, path2) is CertProblem.SUBJECT_NOT_FOUND

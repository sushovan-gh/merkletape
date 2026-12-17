"""Fork lineage committed in the hash chain verifies through ancestry (substrate for M3)."""

from pathlib import Path

import pytest

from helpers import SAMPLE_RUN_ID, build_sample_run, edit_event, requires_crypto, rfc_key
from merkletape.core.events import make_actor
from merkletape.core.hashing import intervention_digest, manifest_digest, payload_digest
from merkletape.core.manifest import environment_fingerprint
from merkletape.core.store.bundle import DirBundle
from merkletape.core.store.writer import RunWriter
from merkletape.core.verify import InvalidReason, Verdict, verify_bundle, verify_run

pytestmark = requires_crypto
FORK_ID = "r_00000000000000f1"


def make_fork(bundle: DirBundle, source_manifest: dict, *, at_seq: int = 4,
              forged_hash: str | None = None) -> dict:
    src_events = [line for line in bundle.events_path(SAMPLE_RUN_ID).read_bytes().splitlines()]
    import json

    src = json.loads(src_events[at_seq])
    fo = {
        "source_run_id": SAMPLE_RUN_ID,
        "source_event_hash": forged_hash or src["event_hash"],
        "source_seq": at_seq,
        "intervention_digest": intervention_digest({"set": "/payload/result", "k": 0}),
    }
    w = RunWriter(bundle, FORK_ID, fork_origin=fo)
    run = make_actor("runtime", "run")
    w.append("RUN_START", {"mode": "HYBRID_FORK"}, run)
    w.append("RUN_END", {"status": "success", "counts": {"events": 2}}, run)
    return w.finalize(
        environment_fingerprint=environment_fingerprint(),
        effect_policy_digest=payload_digest({}),
        ancestors=[{"run_id": SAMPLE_RUN_ID, "root_hash": source_manifest["root_hash"],
                    "manifest_digest": manifest_digest(source_manifest)}],
        signing_key=rfc_key(),
    )


@pytest.fixture
def forked(tmp_path: Path) -> DirBundle:
    bundle, manifest = build_sample_run(tmp_path / "f.mtape", key=rfc_key())
    make_fork(bundle, manifest)
    return bundle


def test_fork_verifies_through_ancestry(forked: DirBundle) -> None:
    res = verify_run(forked, FORK_ID, expected_key_id=rfc_key().key_id)
    assert res.verdict is Verdict.VALID_SIGNED
    first = forked.events_path(FORK_ID).read_bytes().splitlines()[0]
    assert b'"seq":5' in first  # seq continues from source_seq + 1
    assert all(r.ok for r in verify_bundle(forked))


def test_tampered_ancestor_invalidates_fork(forked: DirBundle) -> None:
    edit_event(forked, 1, lambda e: e["payload"].__setitem__("model", "other"))
    res = verify_run(forked, FORK_ID)
    assert res.verdict is Verdict.INVALID
    assert (res.reason, res.seq) == (InvalidReason.ANCESTOR_INVALID, 5)


def test_forged_fork_origin_detected(tmp_path: Path) -> None:
    bundle, manifest = build_sample_run(tmp_path / "g.mtape", key=rfc_key())
    make_fork(bundle, manifest, forged_hash="sha256:" + "9" * 64)
    res = verify_run(bundle, FORK_ID)
    assert (res.reason, res.seq) == (InvalidReason.FORK_ORIGIN_INVALID, 5)

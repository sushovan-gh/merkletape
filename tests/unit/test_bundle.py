import sqlite3
from pathlib import Path

import pytest

from helpers import SAMPLE_RUN_ID, build_sample_run
from merkletape.core.store.bundle import (
    BundleError,
    ZipBundle,
    create_bundle,
    open_bundle,
    pack,
    unpack,
)
from merkletape.core.store.index import reindex
from merkletape.core.verify import Verdict, verify_run


def test_layout_and_magic(tmp_path: Path) -> None:
    bundle, _ = build_sample_run(tmp_path / "a.mtape")
    assert (bundle.path / "MTAPE").read_bytes() == b"MTAPE merkletape/0.1\n"
    assert bundle.run_ids() == [SAMPLE_RUN_ID]
    assert (bundle.path / "runs" / SAMPLE_RUN_ID / "events.jsonl").is_file()
    assert (bundle.path / "runs" / SAMPLE_RUN_ID / "manifest.json").is_file()


def test_pack_is_reproducible_and_verifiable(tmp_path: Path) -> None:
    bundle, _ = build_sample_run(tmp_path / "a.mtape")
    reindex(bundle)  # derived index must not leak into packs
    z1 = pack(bundle.path, tmp_path / "one.mtape.zip")
    z2 = pack(bundle.path, tmp_path / "two.mtape.zip")
    assert z1.read_bytes() == z2.read_bytes()
    zb = open_bundle(z1)
    assert isinstance(zb, ZipBundle)
    assert "index.sqlite" not in zb.list_files()
    assert zb.list_files() == sorted(zb.list_files())
    assert verify_run(zb, SAMPLE_RUN_ID).verdict is Verdict.VALID_UNSIGNED
    out = unpack(z1, tmp_path / "unpacked.mtape")
    assert verify_run(open_bundle(out), SAMPLE_RUN_ID).verdict is Verdict.VALID_UNSIGNED
    assert (out / "runs" / SAMPLE_RUN_ID / "events.jsonl").read_bytes() == (
        bundle.events_path(SAMPLE_RUN_ID).read_bytes()
    )


def test_blobs_are_content_addressed(tmp_path: Path) -> None:
    bundle = create_bundle(tmp_path / "b.mtape")
    d1 = bundle.put_blob(b"hello")
    d2 = bundle.put_blob(b"hello")
    assert d1 == d2 == "sha256:2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    assert bundle.read_blob(d1) == b"hello"


def test_reindex(tmp_path: Path) -> None:
    bundle, manifest = build_sample_run(tmp_path / "a.mtape")
    con = sqlite3.connect(reindex(bundle))
    rows = con.execute("SELECT seq, event_type FROM events ORDER BY seq").fetchall()
    assert [r[1] for r in rows][0] == "RUN_START" and len(rows) == 7
    assert con.execute("SELECT root_hash, status FROM runs").fetchone() == (
        manifest["root_hash"], "success")
    con.close()


def test_bad_bundles(tmp_path: Path) -> None:
    with pytest.raises(BundleError):
        open_bundle(tmp_path / "missing")
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "x").write_text("x")
    with pytest.raises(BundleError):
        open_bundle(tmp_path / "junk")
    with pytest.raises(BundleError):
        create_bundle(tmp_path / "junk")

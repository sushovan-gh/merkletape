import json
from pathlib import Path

import pytest

from helpers import SAMPLE_RUN_ID, build_sample_run, edit_event, requires_crypto
from merkletape.cli import main
from merkletape.core import signing


@requires_crypto
def test_keys_verify_inspect_pack(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    key_path = tmp_path / "keys" / "id_ed25519"
    assert main(["keys", "generate", "-o", str(key_path)]) == 0
    assert (key_path.stat().st_mode & 0o777) == 0o600
    assert main(["keys", "gen", "-o", str(key_path)]) == 2  # refuses to overwrite
    assert main(["keys", "inspect", str(key_path) + ".pub", "--json"]) == 0
    out = capsys.readouterr().out
    key_id = json.loads(out[out.index("{"):])["key_id"]
    key = signing.load(key_path)
    assert key.key_id == key_id

    bundle, _ = build_sample_run(tmp_path / "run.mtape", key=key)
    assert main(["verify", str(bundle.path), "--require-signed", "--expect-key-id", key_id]) == 0
    assert "VALID_SIGNED" in capsys.readouterr().out
    assert main(["verify", str(bundle.path), "--trusted-key", str(key_path) + ".pub"]) == 0
    assert main(["inspect", str(bundle.path), "--events"]) == 0
    assert "TOOL_RESULT" in capsys.readouterr().out
    zpath = tmp_path / "run.mtape.zip"
    assert main(["pack", str(bundle.path), str(zpath)]) == 0
    assert main(["verify", str(zpath), "--json"]) == 0
    assert main(["unpack", str(zpath), str(tmp_path / "copy.mtape")]) == 0
    assert main(["reindex", str(tmp_path / "copy.mtape")]) == 0

    edit_event(bundle, 4, lambda e: e["payload"].__setitem__("status", "error"))
    capsys.readouterr()
    assert main(["verify", str(bundle.path)]) == 1
    assert f"{SAMPLE_RUN_ID}: INVALID(PAYLOAD_DIGEST_MISMATCH, seq=4)" in capsys.readouterr().out


def test_verify_unsigned_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bundle, _ = build_sample_run(tmp_path / "u.mtape")
    assert main(["verify", str(bundle.path)]) == 0
    assert "VALID_UNSIGNED" in capsys.readouterr().out
    assert main(["verify", str(bundle.path), "--require-signed"]) == 1
    assert main(["verify", str(tmp_path / "nope")]) == 2

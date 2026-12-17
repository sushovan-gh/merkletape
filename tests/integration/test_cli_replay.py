"""CLI smoke test: keys -> record -> verify -> replay -> verify-cert, MATCH and DIVERGED."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from helpers import requires_crypto

ROOT = Path(__file__).resolve().parents[2]
AGENT = f"{ROOT / 'examples' / 'refund_agent.py'}:agent"


def mt(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "merkletape", *args], cwd=cwd,
                          capture_output=True, text=True)


@requires_crypto
def test_cli_end_to_end(tmp_path: Path) -> None:
    assert mt("keys", "generate", "-o", "keys/id", cwd=tmp_path).returncode == 0
    r = mt("record", "-o", "runs/r.mtape", "--key", "keys/id", "--agent", AGENT,
           "--input", '{"customer_id": "C-1"}', cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert mt("verify", "runs/r.mtape", "--require-signed", cwd=tmp_path).returncode == 0
    r = mt("replay", "runs/r.mtape", "--agent", AGENT, "--key", "keys/id", "--cert",
           "runs/c.json", cwd=tmp_path)
    assert r.returncode == 0 and "MATCH" in r.stdout, r.stdout + r.stderr
    r = mt("verify-cert", "runs/c.json", "runs/r.mtape", "--require-match", "--json",
           cwd=tmp_path)
    assert r.returncode == 0 and json.loads(r.stdout)["signed"] is True

    # Changing the scripted model's policy does not matter: model output comes from the trace.
    # Changing the agent's own code does: the certificate says where and why.
    drifted = tmp_path / "drifted.py"
    source = (ROOT / "examples" / "refund_agent.py").read_text()
    assert 'return {"answer": msg.content}' in source
    drifted.write_text(source.replace('return {"answer": msg.content}',
                                      'return {"answer": msg.content, "v": 2}'))
    r = mt("replay", "runs/r.mtape", "--agent", f"{drifted}:agent", "--cert", "runs/d.json",
           cwd=tmp_path)
    assert r.returncode == 1
    assert "DIVERGED" in r.stdout and "UNKNOWN" in r.stdout
    cert = json.loads((tmp_path / "runs" / "d.json").read_text())
    div = cert["divergence"]
    assert (div["first_divergent_seq"], div["expected_event_type"]) == (13, "RUN_END")
    assert [d["pointer"] for d in div["field_diffs"]] == ["/payload/output/v"]
    assert mt("verify-cert", "runs/d.json", "runs/r.mtape", cwd=tmp_path).returncode == 0
    assert mt("verify-cert", "runs/d.json", "runs/r.mtape", "--require-match",
              cwd=tmp_path).returncode == 1

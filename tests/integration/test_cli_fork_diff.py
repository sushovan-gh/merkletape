"""CLI smoke tests: fork, diff and shadow on the scripted refund example."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from merkletape.core.store.bundle import open_bundle

ROOT = Path(__file__).resolve().parents[2]
AGENT = f"{ROOT / 'examples' / 'refund_agent.py'}:agent"


def mt(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "merkletape", *args], cwd=cwd,
                          capture_output=True, text=True)


@pytest.fixture()
def recorded(tmp_path: Path) -> tuple[Path, str]:
    r = mt("record", "-o", "r.mtape", "--agent", AGENT, "--input", '{"customer_id": "C-1"}',
           cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    return tmp_path, open_bundle(tmp_path / "r.mtape").run_ids()[0]


def test_fork_set_and_diff(recorded: tuple[Path, str]) -> None:
    cwd, rid = recorded
    (cwd / "balance.json").write_text("5000")
    r = mt("fork", "r.mtape", "--at", "5", "--agent", AGENT,
           "--set", "/payload/result/balance_cents=@balance.json", "--json", cwd=cwd)
    assert r.returncode == 0, r.stderr
    child = json.loads(r.stdout)
    assert child["source_run_id"] == rid and child["fork_origin"]["source_seq"] == 4
    assert child["guard"]["violations"] == 1
    assert mt("verify", "r.mtape", "--run", child["run_id"], cwd=cwd).returncode == 0

    d = mt("diff", "r.mtape", rid, child["run_id"], "--json", cwd=cwd)
    assert d.returncode == 1  # the runs differ
    report = json.loads(d.stdout)
    assert report["shared_prefix_len"] == 5
    assert report["first_divergence"]["seq_a"] == 5
    assert report["b"]["blocked_unsafe_actions"][0]["tool"] == "issue_refund"
    text = mt("diff", "r.mtape", rid, child["run_id"], cwd=cwd).stdout
    assert "/payload/result/balance_cents: 1250 -> 5000" in text
    md = mt("diff", "r.mtape", rid, child["run_id"], "--format", "md", cwd=cwd).stdout
    assert md.startswith("**diff**")


def test_identity_fork_diff_is_clean_and_fault_fork(recorded: tuple[Path, str]) -> None:
    cwd, rid = recorded
    r = mt("fork", "r.mtape", "--at", "5", "--agent", AGENT, "--json", cwd=cwd)
    child = json.loads(r.stdout)
    assert child["status"] == "success"
    assert mt("diff", "r.mtape", rid, child["run_id"], cwd=cwd).returncode == 0
    r = mt("fork", "r.mtape", "--run", rid, "--at", "5", "--agent", AGENT, "--fault", "RATE_LIMIT",
           "--param", "retry_after_s=3", cwd=cwd)
    assert r.returncode == 0, r.stderr
    assert "fault injected: RATE_LIMIT" in r.stdout and "verify: VALID_UNSIGNED" in r.stdout


def test_fork_usage_errors(recorded: tuple[Path, str]) -> None:
    cwd, _ = recorded
    r = mt("fork", "r.mtape", "--at", "2", "--agent", AGENT, "--set", "/payload/x=1", cwd=cwd)
    assert r.returncode == 2 and "TOOL_RESULT or LLM_RESPONSE" in r.stderr
    r = mt("fork", "r.mtape", "--at", "5", "--agent", AGENT, "--set", "/result=1", cwd=cwd)
    assert r.returncode == 2


def test_shadow_cli(recorded: tuple[Path, str]) -> None:
    cwd, rid = recorded
    r = mt("shadow", "r.mtape", "--agent", AGENT, "--run", rid, "--cert", "s.json", cwd=cwd)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "MATCH (LIVE_SHADOW" in r.stdout
    assert mt("verify-cert", "s.json", "r.mtape", "--require-match", cwd=cwd).returncode == 0

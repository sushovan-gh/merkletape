"""CLI smoke tests for merkletape chaos (single fault, sweep, plan file)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from merkletape.core.store.bundle import open_bundle

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "examples" / "chaos_demo.py"


def mt(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "merkletape", *args], cwd=cwd,
                          capture_output=True, text=True)


@pytest.fixture()
def recorded(tmp_path: Path) -> tuple[Path, str]:
    r = mt("record", "-o", "r.mtape", "--agent", f"{DEMO}:agent",
           "--input", '{"customer_id": "C-1"}', cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    return tmp_path, open_bundle(tmp_path / "r.mtape").run_ids()[0]


def test_single_fault_json(recorded: tuple[Path, str]) -> None:
    cwd, rid = recorded
    r = mt("chaos", "r.mtape", "--run", rid, "--agent", f"{DEMO}:agent",
           "--oracle", f"{DEMO}:oracle", "--fault", "RATE_LIMIT", "--param", "burst=2",
           "--k", "0", "-n", "3", "--bootstrap", "100", "--json", cwd=cwd)
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    assert [c["fault_type"] for c in rep["cells"]] == ["RATE_LIMIT"]
    cell = rep["cells"][0]
    assert cell["params"]["burst"] == 2 and cell["summary"]["n_fault"] == 3
    assert cell["summary"]["successes_fault"] == 3  # two 429s, then the third attempt succeeds
    assert (cwd / rep["results_path"]).is_file()


def test_sweep_table_and_plan_file(recorded: tuple[Path, str]) -> None:
    cwd, rid = recorded
    r = mt("chaos", "r.mtape", "--run", rid, "--agent", f"{DEMO}:agent", "--sweep",
           "-n", "2", "--bootstrap", "50", cwd=cwd)
    assert r.returncode == 0, r.stderr
    assert "SILENT_CORRUPTION" in r.stdout and "Wilson 95%" in r.stdout
    plan = {"plan_version": "merkletape-plan/0.1", "name": "t", "targets": [1],
            "faults": [{"fault_type": "TIMEOUT", "params": {"after_ms": 10}}],
            "trials": 2, "seed": 1, "bootstrap_resamples": 50}
    (cwd / "plan.json").write_text(json.dumps(plan))
    r = mt("chaos", "r.mtape", "--run", rid, "--agent", f"{DEMO}:agent", "--plan", "plan.json",
           "--json", cwd=cwd)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["cells"][0]["tool"] == "issue_refund"


def test_chaos_usage_errors(recorded: tuple[Path, str]) -> None:
    cwd, rid = recorded
    r = mt("chaos", "r.mtape", "--run", rid, "--agent", f"{DEMO}:agent", cwd=cwd)
    assert r.returncode == 2
    r = mt("chaos", "r.mtape", "--run", rid, "--agent", f"{DEMO}:agent", "--fault", "NOPE",
           cwd=cwd)
    assert r.returncode == 2
    r = mt("chaos", "r.mtape", "--run", rid, "--agent", f"{DEMO}:agent", "--fault", "TIMEOUT",
           "--k", "9", cwd=cwd)
    assert r.returncode == 2

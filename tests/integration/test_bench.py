"""`merkletape bench` harness: breaker ground truth, a quick end-to-end run and the CLI."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("mcp", "langgraph", "agents")),
    reason="needs merkletape[bench]",
)

FRAMEWORKS = ["mcp", "langgraph", "openai_agents"]


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_breakers_diagnosed_exactly(tmp_path: Path, fw: str) -> None:
    from merkletape.bench.breakers import BREAKERS, SUPPLEMENTARY, run_breaker

    for b in BREAKERS + SUPPLEMENTARY:
        r = run_breaker(b, fw, tmp_path / b)
        if not r.applicable:
            assert (b, fw) in {("B1", "openai_agents"), ("B11", "langgraph"),
                               ("B11", "openai_agents")}
            continue
        assert r.virtualized["verdict"] == "MATCH", (b, r)
        assert r.exact, (b, r.expected, r.unvirtualized)
        assert r.executor_calls_in_replay == 0


def test_quick_bench_writes_results(tmp_path: Path) -> None:
    from merkletape.bench.harness import BenchConfig, run_bench

    cfg = BenchConfig(suites=("overhead", "fidelity", "chaos"), frameworks=("mcp",),
                      workloads=("w2_refund",), overhead_trials=3, warmup=1, fidelity_runs=2,
                      chaos_trials=1, bootstrap_resamples=50, out=tmp_path / "res")
    res = run_bench(cfg)
    (oh,) = res["overhead"]
    assert oh["replay"]["matched"] == oh["replay"]["runs"] == 3
    assert oh["replay"]["executor_calls"] == oh["replay"]["model_calls"] == 0
    assert all(c["replay_match"] == c["runs"] for c in res["fidelity"])
    assert all(c["identity_fork_ok"] == c["identity_forks"] for c in res["fidelity"])
    assert res["chaos"][0]["real_irreversible_executions"] == 0
    data = json.loads((tmp_path / "res" / "results.json").read_text())
    assert data["environment"]["packages"]["mcp"]
    assert "Recording overhead" in (tmp_path / "res" / "summary.md").read_text()


def test_cli_bench_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from merkletape.cli.main import main

    rc = main(["bench", "--suite", "breakers", "--framework", "langgraph", "--json",
               "--out", str(tmp_path / "out")])
    assert rc == 0
    head = json.loads(capsys.readouterr().out)
    assert head["breakers"]["exact_matches"] == head["breakers"]["cases"] == 10
    assert (tmp_path / "out" / "summary.md").exists()

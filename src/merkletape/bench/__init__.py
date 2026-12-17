"""Cross-framework replay-fidelity, overhead, breaker and chaos benchmark harness
(docs/architecture.md section 5). Run it with: merkletape bench."""

from merkletape.bench.harness import SUITES, BenchConfig, run_bench

__all__ = ["SUITES", "BenchConfig", "run_bench"]

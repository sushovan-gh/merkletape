# Changelog

## Unreleased

- M0: packaging, CLI skeleton, CI (pytest, ruff, mypy on Python 3.11-3.13).
- M1: MT-JCS canonical JSON, domain-separated SHA-256 event and observation chains, run
  manifest with optional Ed25519 signature, .mtape bundle (directory and reproducible ZIP),
  `verify`, `inspect`, `pack`/`unpack`, `keys`, `reindex`.
- M2: recording API (`run`/`record`, `wrap_llm` for OpenAI-compatible clients, `@tool`,
  `mt.clock`/`rng`/`uuid4`/`env`, `BoundaryGuard`), offline `replay` with signed
  Replay Certificates and an 11-reason divergence classifier, `record`/`replay`/`verify-cert`
  commands.
- M3: branch-aware forking (`fork`: deterministic prefix replay, tool-result / model-response
  overrides, fault interventions, hashed fork_origin, signed child manifests, full ancestry
  verification and lineage replay), the effect-class x mode side-effect guard for HYBRID_FORK
  and LIVE_SHADOW (sandboxes, compensators, simulators, idempotency keys; IRREVERSIBLE calls
  never execute), staleness checks with STALE_EXTERNAL_STATE detection, `shadow`, trajectory
  `diff` (text/JSON/Markdown) and the `fork`, `diff` and `shadow` commands.
- M4: fault library (LATENCY_SPIKE, TIMEOUT, PARTIAL_FAILURE, MALFORMED_PAYLOAD, STALE_DATA,
  RATE_LIMIT, SILENT_CORRUPTION) recorded as `FAULT_INJECTED` events, JSON experiment plans with
  digests and sweeps, the paired fault/control runner (recovery rate, success delta, retry
  amplification, unsafe-attempt rate, steps to recovery), Wilson / Newcombe / seeded bootstrap
  intervals and Holm correction, the `chaos` command and an offline end-to-end example.
- M5: optional framework adapters with `mcp`, `langgraph`, `openai-agents`, `all` and `bench`
  extras (the core stays dependency-free): raw MCP client and JSON-RPC proxies (tools/list and
  tools/call, schema digests, annotation-derived effect classes, state probes, offline replay
  without connecting), LangGraph chat-model and tool wrappers, and an OpenAI Agents SDK model
  provider and FunctionTool wrapper. Core additions: async model and tool calls with recorded
  completion order re-imposed on replay, streamed responses (assembled, with an unhashed chunk
  digest in `obs.info`), canonical values returned in RECORD, framework-internal reads ignored
  by `BoundaryGuard`, and SDK_DRIFT for changed tool schemas. Real-SDK integration tests
  (in-process and stdio MCP servers, LangGraph `StateGraph` + `ToolNode`, Agents `Runner`) and
  the three canonical benchmark workloads under each framework.
- M6: `merkletape bench`. Its suites: recording overhead (interleaved baseline, recorded and
  signed arms, p50/p95/p99, paired per-step overhead with bootstrap CI, bytes per step for the
  event log, bundle and packed archive, replay throughput), replay fidelity (offline MATCH,
  bit-identical event hashes, identity forks), the B1-B11 replay-breaker suite plus S1-S3
  (ground truth computed from each recording, virtualized and unvirtualized arms, precision and
  recall on the first divergent seq and reason) and a paired chaos slice on the refund workflow
  (recovery, success delta, unsafe-attempt and block rates with 95% intervals, and real
  irreversible executions counted independently). Writes JSON plus a Markdown summary with
  environment metadata; the committed results are in `bench/results/`. Fix: a fork inside a
  concurrent fan-out now applies its intervention to the call recorded at the fork point, and
  calls still in flight there receive their own recorded results.

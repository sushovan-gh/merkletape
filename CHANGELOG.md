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

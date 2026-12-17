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

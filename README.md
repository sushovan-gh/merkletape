# Merkletape

Verifiable deterministic replay, forking and fault injection for tool-using LLM agents.

Merkletape records the non-deterministic boundary of an agent run (model calls, tool calls,
clock/RNG/env reads and external-state digests) into a tamper-evident, branch-aware Merkle
hash chain. A recorded run can be verified, replayed offline without touching any live model
or tool, and checked with a signed Replay Certificate that either proves an exact match or
names the first divergent event and a typed reason.

> Status: pre-alpha (`0.1.0.dev0`). The design is in [docs/architecture.md](docs/architecture.md).

## Install

```bash
pip install -e ".[signing]"      # Ed25519 signing via the optional cryptography extra
pip install -e ".[signing,dev]"  # plus test and lint tooling
```

The core depends only on the Python standard library. Without the `signing` extra, runs are
recorded with `"signature": null` and reported as `VALID_UNSIGNED`; nothing is ever silently
treated as signed.

## License

MIT. See [LICENSE](LICENSE).

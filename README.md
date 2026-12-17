# Merkletape

Verifiable deterministic replay, forking and fault injection for tool-using LLM agents.

Merkletape records the non-deterministic boundary of an agent run (model calls, tool calls,
clock/RNG/env reads and external-state digests) into a tamper-evident, branch-aware Merkle
hash chain. A recorded run can be verified, replayed offline without touching any live model
or tool, and checked with a signed Replay Certificate that either proves an exact match or
names the first divergent event and a typed reason.

> Status: pre-alpha (`0.1.0.dev0`). Implemented: trace core, signing, verification, recording
> and offline replay with certificates (milestones M0-M2 of
> [docs/architecture.md](docs/architecture.md)). Forking, the side-effect guard matrix for
> hybrid/shadow modes, fault injection and the cross-framework benchmark are not implemented yet.

## Install

```bash
pip install -e ".[signing]"      # Ed25519 signing via the optional cryptography extra
pip install -e ".[signing,dev]"  # plus test and lint tooling
```

The core depends only on the Python standard library. Without the `signing` extra, runs are
recorded with `"signature": null` and reported as `VALID_UNSIGNED`; nothing is ever silently
treated as signed.

## Quick start (CLI)

The example agent uses a scripted fake model, so no API key or network is needed.

```bash
merkletape keys generate -o keys/id_ed25519
merkletape record -o runs/refund.mtape --key keys/id_ed25519 \
    --agent examples/refund_agent.py:agent --input '{"customer_id": "C-1"}'
merkletape verify runs/refund.mtape --require-signed      # VALID_SIGNED
merkletape inspect runs/refund.mtape --events
merkletape replay runs/refund.mtape --agent examples/refund_agent.py:agent \
    --key keys/id_ed25519 --cert runs/refund.cert.json     # MATCH, zero live calls
merkletape verify-cert runs/refund.cert.json runs/refund.mtape --require-match
merkletape pack runs/refund.mtape runs/refund.mtape.zip  # reproducible single file
```

## Python API

```python
import merkletape as mt
from merkletape import Effect, StateObservation

def agent(rt, task_input):
    llm = rt.wrap_llm(openai_compatible_client)          # client.chat.completions.create

    @rt.tool(effect=Effect.READ_ONLY,
             state_probe=lambda a: StateObservation(f"crm/{a['customer_id']}", version_token=7))
    def get_customer(customer_id: str) -> dict: ...

    @rt.tool(effect=Effect.IRREVERSIBLE)                  # undeclared tools default to this
    def issue_refund(customer_id: str, amount_cents: int, reference: str) -> dict: ...

    now = mt.clock.now_ns()                               # recorded as CLOCK_READ
    ref = str(mt.uuid4())                                 # recorded as RNG_SAMPLE
    ...

mt.run("runs/refund.mtape", agent, {"customer_id": "C-1"}, signing_key=mt.keys.load(path))
result = mt.replay("runs/refund.mtape", agent)            # offline; tools and model never run
print(result.certificate.data["verdict"])                 # MATCH or DIVERGED
```

On `DIVERGED`, the certificate gives `first_divergent_seq`, the expected and actual event
hashes, JSON-pointer field diffs and one of 11 typed reasons (for example
`UNRECORDED_NONDETERMINISM` when agent code calls `time.time()` directly and the opt-in
`BoundaryGuard` saw it, or `UNRECORDED_SIDE_EFFECT` when a replay attempts a tool call that
was never recorded; that call is never executed).

## Development

```bash
pytest -v
ruff check src tests
mypy src
```

## License

MIT. See [LICENSE](LICENSE).

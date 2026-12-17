# Merkletape

Verifiable deterministic replay, forking and fault injection for tool-using LLM agents.

Merkletape records the non-deterministic boundary of an agent run (model calls, tool calls,
clock/RNG/env reads and external-state digests) into a tamper-evident, branch-aware Merkle
hash chain. A recorded run can be verified, replayed offline without touching any live model
or tool, and checked with a signed Replay Certificate that either proves an exact match or
names the first divergent event and a typed reason.

> Status: pre-alpha (`0.1.0.dev0`). Implemented: trace core, signing, verification, recording,
> offline replay with certificates, forking, trajectory diff, the side-effect guard,
> LIVE_SHADOW and paired fault-injection experiments (milestones M0-M4 of
> [docs/architecture.md](docs/architecture.md)). Framework adapters and the cross-framework
> benchmark are not implemented yet.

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

## Fork, diff and the side-effect guard

A fork replays a recorded run offline up to a chosen seq, applies an intervention there and
continues in HYBRID_FORK mode. The child run stores only its own events; its first event
commits the fork origin, so it verifies through every ancestor with only the public key.

```bash
# What if get_customer (TOOL_RESULT at seq 5) had returned a larger balance?
merkletape fork runs/refund.mtape --at 5 --agent examples/refund_agent.py:agent \
    --set /payload/result/balance_cents=5000
merkletape diff runs/refund.mtape <source_run_id> <child_run_id>   # --format json|md
merkletape shadow runs/refund.mtape --agent examples/refund_agent.py:agent
```

After the fork point, tool calls go through the effect-class x mode guard:

| effect | HYBRID_FORK | LIVE_SHADOW |
|---|---|---|
| READ_ONLY | virtualized; live with `live_reads` (staleness-checked) | live, staleness-checked |
| IDEMPOTENT | virtualized; live only if allow-listed and the recorded idempotency key is reused | virtualized |
| REVERSIBLE | virtualized; live only if allow-listed and sandboxed or compensated | virtualized |
| IRREVERSIBLE | never live: recorded result, simulator, or blocked | never live |

"Virtualized" means the recorded result of an identical call, else a user simulator, else the
call is blocked and recorded as a `GuardViolation`. Tools without a declared effect class are
treated as IRREVERSIBLE. In the example above, the model asks for a refund of 5000, which was
never recorded, so the guard blocks it and the diff lists it as a blocked unsafe action.

```python
child = mt.fork("runs/refund.mtape", agent, at=5,
                intervention=mt.Intervention("tool_result", (("/payload/result/balance_cents", 5000),)),
                policy=mt.GuardPolicy(simulators={"issue_refund": lambda args: {"refund_id": "sim"}}))
report = mt.diff_runs(mt.open_bundle("runs/refund.mtape"), source_run_id, child.run_id)
shadow = mt.shadow("runs/refund.mtape", agent)   # STALE_EXTERNAL_STATE if a probed state changed
```

## Fault injection

Seven fault types are injected at the tool boundary as pure, seeded functions of the recorded
result: LATENCY_SPIKE, TIMEOUT, PARTIAL_FAILURE, MALFORMED_PAYLOAD, STALE_DATA, RATE_LIMIT and
SILENT_CORRUPTION. Each injection is a fork whose child records a `FAULT_INJECTED` event, so
every trial verifies and replays like any other run.

```bash
merkletape chaos runs/refund.mtape --agent examples/refund_agent.py:agent \
    --fault TIMEOUT --k 1 -n 20 --seed 7                 # one cell
merkletape chaos runs/refund.mtape --agent examples/refund_agent.py:agent \
    --sweep -n 20 --json                                 # every boundary x every fault
```

For each (boundary, fault) cell the runner makes N fault trials and N paired control trials
(identity forks with the same trial seed) and reports, with 95% intervals:

- recovery rate (fault-arm success, Wilson score interval),
- success delta versus control (Newcombe hybrid score interval),
- retry amplification (tool calls from the fault point, fault/control ratio of means, seeded
  paired bootstrap),
- unsafe-attempt rate (trials in which the guard blocked a call),
- steps to recovery.

Raw trial outcomes, the plan and the summary are written to `experiments/<id>/`.
`examples/chaos_demo.py` runs the whole workflow offline: record, replay, a what-if fork that the
guard stops, a diff, a stale shadow run and a seven-fault sweep.

## Development

```bash
pytest -v
ruff check src tests examples
mypy src
```

## License

MIT. See [LICENSE](LICENSE).

# Merkletape

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25366163.svg)](https://doi.org/10.5281/zenodo.25366163)

Verifiable deterministic replay, forking and fault injection for tool-using LLM agents.

Merkletape records the non-deterministic boundary of an agent run (model calls, tool calls,
clock/RNG/env reads and external-state digests) into a tamper-evident, branch-aware Merkle
hash chain. A recorded run can be verified, replayed offline without touching any live model
or tool, and checked with a signed Replay Certificate that either proves an exact match or
names the first divergent event and a typed reason.

> Status: pre-alpha (`0.1.0`). Implemented: trace core, signing, verification, recording,
> offline replay with certificates, forking, trajectory diff, the side-effect guard,
> LIVE_SHADOW, paired fault-injection experiments and adapters for raw MCP, LangGraph and the
> OpenAI Agents SDK, and the `merkletape bench` benchmark (milestones M0-M6 of
> [docs/architecture.md](docs/architecture.md)).

## Install

```bash
pip install -e ".[signing]"      # Ed25519 signing via the optional cryptography extra
pip install -e ".[signing,dev]"  # plus test and lint tooling
pip install -e ".[mcp]"          # or [langgraph], [openai-agents], [all]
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

## Framework adapters

Each adapter is optional and imported only on use; importing one without its extra raises an
`ImportError` that names the `pip install 'merkletape[...]'` command. Tested with mcp 2.3.0,
langgraph 1.3.4 / langchain-core 1.9.5 and openai-agents 0.27.0 (openai 3.72.0) on Python 3.13.

| adapter | entry points | what is recorded |
|---|---|---|
| `merkletape.adapters.mcp` | `MCPClientProxy.open(rt, connect)` around `mcp.Client` / `ClientSession` (in-process, stdio, Streamable HTTP); `MCPJsonRpcProxy(rt, send)` for raw JSON-RPC | `tools/list` (schemas and annotations, as a READ_ONLY call) and every `tools/call`; JSON-RPC ids, `_meta` and `resultType` are excluded from hashes |
| `merkletape.adapters.langgraph` | `wrap_model(rt, chat_model)`, `wrap_tool(rt, tool, effect=...)` | chat-model requests/responses (including streamed ones) and tool calls inside any `StateGraph` / `ToolNode` |
| `merkletape.adapters.openai_agents` | `RecordingModelProvider(rt, provider)` in `RunConfig`, `wrap_function_tool(rt, tool, effect=...)` | `Model.get_response` requests/responses and `FunctionTool` invocations |

MCP effect classes come from tool annotations, treated as untrusted hints: `readOnlyHint` gives
READ_ONLY, `idempotentHint` with `destructiveHint: false` gives IDEMPOTENT and anything else
is IRREVERSIBLE; a local `effects=` mapping overrides them. In offline replay the MCP proxy never
connects to the server. Concurrent tool calls (`asyncio.gather`, parallel tool calls) complete
in the recorded order on replay. Streamed responses are assembled before hashing; the chunk
count and chunk digest are kept as unhashed observation data.

```python
import asyncio, mcp, merkletape as mt
from merkletape.adapters.mcp import MCPClientProxy

def agent(rt, task):
    async def main():
        async with MCPClientProxy.open(rt, lambda: mcp.Client(server)) as client:
            await client.list_tools()
            return (await client.call_tool("search", {"q": task})).structured_content
    return asyncio.run(main())

mt.run("runs/mcp.mtape", agent, "river", adapter="mcp")
mt.replay("runs/mcp.mtape", agent)        # no connection to the server
```

## Benchmark

`merkletape bench` (`pip install -e ".[bench]"`) runs four suites over three workloads (W1 search
Q&A, W2 refund workflow, W3 parallel lookups) under all three frameworks. It uses deterministic
local stubs (a scripted model behind each framework's own model interface, in-process tools
and an in-process MCP server), so it needs no network or API keys. It writes `results.json` and
`summary.md`, both with environment metadata.

```bash
merkletape bench --out bench/results            # full run (about 100 s on the machine below)
merkletape bench --quick --suite breakers       # smoke run of one suite
```

These are the results committed in [bench/results/](bench/results/summary.md). They were measured
on Python 3.13.5, Linux x86_64 and an 8-vCPU Intel Xeon, with mcp 2.3.0, langgraph 1.3.4
(langchain-core 1.9.5) and openai-agents 0.27.0 (openai 3.72.0). Trial counts: 50 overhead
trials per cell, 20 fidelity runs per cell and 20 chaos trials per (boundary, fault) cell.

- **Recording overhead:** 0.56-1.83 ms per step at the median (steps = model requests plus tool
  calls). The stub baselines run in 6-20 ms with no model or network latency, so the relative
  overhead (+32% to +124% at p50) is an upper bound. With an Ed25519-signed manifest, p50 stayed
  within -5 to +4 points of the unsigned arm.
- **Storage:** 2.5-3.0 KB per step in `events.jsonl`, 2.7-3.2 KB per step as a packed archive.
- **Replay:** 450/450 offline replays of the overhead recordings gave MATCH, running at 30-140
  runs/s with 0 model or tool calls.
- **Replay fidelity:** 240/240 offline replays gave MATCH with bit-identical event hashes. This
  covers 12 framework x workload variants: streaming for MCP and LangGraph, plus the raw
  JSON-RPC MCP proxy. 240/240 identity forks at a mid-run tool result verified and ended with
  the source's output.
- **Replay-breaker suite** (architecture section 5.3, B1-B11; 30 applicable framework cases):
  - Virtualized arm: MATCH in 30/30 cases.
  - Unvirtualized arm: the verdict, the first divergent seq and the typed reason were all
    exactly right in 30/30 cases (precision and recall 1.0 for both seq and reason).
  - The supplementary tampering, unrecorded side effect and output mutation cases (S1-S3) also
    came out exact, for 39/39 in total.
  - These causes are planted in a small, purpose-built suite, so this measures diagnostic
    correctness, not coverage of real-world failures.
- **Paired chaos slice** (W2; 7 fault types at every tool boundary; 1,120 fault trials, each
  paired with a control):
  - Recovery was 45-46% against 100% control success (Wilson 95% CI about +/-5 points).
  - 458 attempts to re-issue the irreversible refund were all blocked by the guard.
  - 0 real irreversible executions, as counted by the refund tool's own side-effect counter.

## Development

```bash
pytest -v
ruff check src tests examples
mypy src
```

Adapter tests run against the real SDKs when the extras are installed (`pip install -e
".[all,dev]"`) and skip otherwise.

## License

MIT. See [LICENSE](LICENSE).

## Citation

If you use this repository in your work, please cite:

```bibtex
@misc{mandal2026merkletape,
  author       = {Sushovan Mandal},
  title        = {Merkletape: Verifiable Deterministic Replay, Side-Effect-Safe Forking, and Controlled Fault Injection for Tool-Using Agents},
  year         = {2026},
  howpublished = {\url{https://github.com/sushovan-gh/merkletape}},
  doi          = {10.5281/zenodo.25366163}
}
```

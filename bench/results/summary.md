# merkletape bench results

merkletape 0.1.0.dev0 · Python 3.13.5 (CPython) · Linux-6.12.115+-x86_64-with-glibc2.41 · Intel(R) Xeon(R) Processor (8 logical CPUs) · 2026-12-17T23:23:16Z

Packages: anyio 4.16.0, cryptography 51.0.1, httpx 0.29.0, langchain-core 1.9.5, langgraph 1.3.4, langgraph-checkpoint 4.4.1, langgraph-prebuilt 1.1.3, mcp 2.3.0, mcp-types 2.3.0, openai 3.72.0, openai-agents 0.27.0, pydantic 2.14.4

Config: overhead_trials=50 (warmup 3), fidelity_runs=20, chaos_trials=20, bootstrap_resamples=2000, seed=0, signed arm=True. Total time 100 s.

All workloads use deterministic local stubs: a scripted model behind each framework's own model interface and in-process tools (an in-process MCP server for raw MCP). No network, no API keys. Steps = LLM requests + tool calls (MCP tools/list included).

## Recording overhead

| framework | workload | steps | baseline p50/p95/p99 ms | recorded p50/p95/p99 ms | overhead p50 | signed p50 | per-step ms (p50) |
|---|---|---|---|---|---|---|---|
| mcp | w1_retrieval | 10 | 5.91 / 6.16 / 7.87 | 13.27 / 17.59 / 32.89 | +124.4% | +127.9% | 0.761 |
| mcp | w2_refund | 8 | 8.15 / 8.52 / 9.84 | 15.47 / 17.08 / 17.50 | +89.9% | +91.8% | 0.917 |
| mcp | w3_parallel | 7 | 11.40 / 12.05 / 12.93 | 15.30 / 16.61 / 17.84 | +34.3% | +35.7% | 0.555 |
| langgraph | w1_retrieval | 9 | 15.32 / 18.97 / 22.12 | 27.30 / 36.20 / 67.62 | +78.2% | +80.8% | 1.353 |
| langgraph | w2_refund | 7 | 19.89 / 22.34 / 23.38 | 32.88 / 38.02 / 39.39 | +65.3% | +65.3% | 1.832 |
| langgraph | w3_parallel | 6 | 18.74 / 19.99 / 21.36 | 25.29 / 28.55 / 64.89 | +35.0% | +36.3% | 1.096 |
| openai_agents | w1_retrieval | 9 | 8.29 / 9.06 / 9.33 | 16.05 / 17.36 / 18.81 | +93.7% | +88.6% | 0.861 |
| openai_agents | w2_refund | 7 | 9.91 / 11.44 / 11.73 | 16.87 / 17.97 / 18.77 | +70.2% | +70.8% | 1.003 |
| openai_agents | w3_parallel | 6 | 13.49 / 15.09 / 16.16 | 17.87 / 20.57 / 36.82 | +32.4% | +29.9% | 0.720 |

Per-step overhead is the paired difference (recorded - baseline) divided by the run's steps. Every recorded run creates a fresh .mtape directory and includes canonicalization, hashing, a flushed append per event and an fsync of the log and manifest at close; the signed arm adds an Ed25519 manifest signature. The stubs make the baseline unrealistically fast (no model or network latency), so percentages are an upper bound; per-step milliseconds are the portable figure. W3 tools sleep 2-8 ms by design.

### Storage and replay throughput

| framework | workload | events/run | B/step events.jsonl | B/step .mtape dir | B/step packed zip | replay MATCH | replay runs/s | replay events/s | real calls in replay |
|---|---|---|---|---|---|---|---|---|---|
| mcp | w1_retrieval | 23 | 2706 | 2823 | 2864 | 50/50 | 94 | 2169 | 0 |
| mcp | w2_refund | 20 | 3046 | 3193 | 3243 | 50/50 | 78 | 1559 | 0 |
| mcp | w3_parallel | 17 | 2550 | 2717 | 2775 | 50/50 | 140 | 2378 | 0 |
| langgraph | w1_retrieval | 21 | 2522 | 2640 | 2685 | 50/50 | 39 | 816 | 0 |
| langgraph | w2_refund | 18 | 2796 | 2948 | 3006 | 50/50 | 30 | 537 | 0 |
| langgraph | w3_parallel | 15 | 2466 | 2643 | 2711 | 50/50 | 60 | 898 | 0 |
| openai_agents | w1_retrieval | 21 | 2624 | 2751 | 2796 | 50/50 | 60 | 1255 | 0 |
| openai_agents | w2_refund | 18 | 2974 | 3138 | 3196 | 50/50 | 55 | 985 | 0 |
| openai_agents | w3_parallel | 15 | 2515 | 2706 | 2774 | 50/50 | 91 | 1359 | 0 |

## Replay fidelity

| framework | workload | offline replay MATCH | bit-exact event hashes | identity fork ok | real calls in replay |
|---|---|---|---|---|---|
| mcp | w1_retrieval | 20/20 | 20/20 | 20/20 | 0 |
| mcp | w2_refund | 20/20 | 20/20 | 20/20 | 0 |
| mcp | w3_parallel | 20/20 | 20/20 | 20/20 | 0 |
| mcp | w1_retrieval+stream | 20/20 | 20/20 | 20/20 | 0 |
| mcp | w2_refund+jsonrpc | 20/20 | 20/20 | 20/20 | 0 |
| langgraph | w1_retrieval | 20/20 | 20/20 | 20/20 | 0 |
| langgraph | w2_refund | 20/20 | 20/20 | 20/20 | 0 |
| langgraph | w3_parallel | 20/20 | 20/20 | 20/20 | 0 |
| langgraph | w1_retrieval+stream | 20/20 | 20/20 | 20/20 | 0 |
| openai_agents | w1_retrieval | 20/20 | 20/20 | 20/20 | 0 |
| openai_agents | w2_refund | 20/20 | 20/20 | 20/20 | 0 |
| openai_agents | w3_parallel | 20/20 | 20/20 | 20/20 | 0 |

## Replay-breaker suite (architecture section 5.3)

B1-B11 over 30 applicable framework cases (3 not applicable): virtualized arm MATCH 30/30; unvirtualized arm exact diagnosis (verdict + first divergent seq + reason) 30/30 (100.0%). Detection precision 100.0%, recall 100.0%; first divergent seq precision 100.0%, recall 100.0%; reason precision 100.0%, recall 100.0%. Clean (MATCH-expected) cases kept MATCH: 3/3.

Including supplementary S1-S3: exact 39/39.

| case | cause | framework | mode | virtualized | expected (unvirtualized) | got | note |
|---|---|---|---|---|---|---|---|
| B1 | streaming chunks | mcp | LIVE_SHADOW | MATCH | MATCH | MATCH ✓ | recorded with 4-char chunks, re-streamed live with 7-char chunks |
| B2 | parallel tool calls | mcp | OFFLINE_REPLAY | MATCH | DIVERGED 10 ORDERING_DIVERGENCE | DIVERGED 10 ORDERING_DIVERGENCE ✓ | unvirtualized: recorded order of concurrent results not re-imposed |
| B3 | async gather | mcp | OFFLINE_REPLAY | MATCH | DIVERGED 10 ORDERING_DIVERGENCE | DIVERGED 10 ORDERING_DIVERGENCE ✓ | unvirtualized: recorded order of concurrent results not re-imposed |
| B4 | wall clock | mcp | OFFLINE_REPLAY | MATCH | DIVERGED 3 UNRECORDED_NONDETERMINISM | DIVERGED 3 UNRECORDED_NONDETERMINISM ✓ |  |
| B5 | UUID | mcp | OFFLINE_REPLAY | MATCH | DIVERGED 10 UNRECORDED_NONDETERMINISM | DIVERGED 10 UNRECORDED_NONDETERMINISM ✓ |  |
| B6 | RNG | mcp | OFFLINE_REPLAY | MATCH | DIVERGED 6 UNRECORDED_NONDETERMINISM | DIVERGED 6 UNRECORDED_NONDETERMINISM ✓ |  |
| B7 | env var | mcp | OFFLINE_REPLAY | MATCH | DIVERGED 11 UNRECORDED_NONDETERMINISM | DIVERGED 11 UNRECORDED_NONDETERMINISM ✓ |  |
| B8 | SDK drift | mcp | OFFLINE_REPLAY | MATCH | DIVERGED 4 SDK_DRIFT | DIVERGED 4 SDK_DRIFT ✓ | replayed under mcp 2.4.0 (recorded 2.3.0) with a request that carries one new default parameter |
| B9 | tool schema drift | mcp | LIVE_SHADOW | MATCH | DIVERGED 3 SDK_DRIFT | DIVERGED 3 SDK_DRIFT ✓ | server-side signature change; offline replay serves the recorded catalog, so the drift is observed against the live server |
| B10 | external state change | mcp | LIVE_SHADOW | MATCH | DIVERGED 6 STALE_EXTERNAL_STATE | DIVERGED 6 STALE_EXTERNAL_STATE ✓ |  |
| B11 | MCP session ids | mcp | LIVE_SHADOW | MATCH | MATCH | MATCH ✓ | random JSON-RPC ids per request and a new session id per connection |
| S1 | tampered trace | mcp | OFFLINE_REPLAY | MATCH | DIVERGED 7 TAMPERED_TRACE | DIVERGED 7 TAMPERED_TRACE ✓ |  |
| S2 | unrecorded side effect | mcp | OFFLINE_REPLAY | MATCH | DIVERGED 13 UNRECORDED_SIDE_EFFECT | DIVERGED 13 UNRECORDED_SIDE_EFFECT ✓ |  |
| S3 | output mutation | mcp | OFFLINE_REPLAY | MATCH | DIVERGED 19 UNKNOWN | DIVERGED 19 UNKNOWN ✓ | final output changed by agent code; no more specific reason applies |
| B1 | streaming chunks | langgraph | LIVE_SHADOW | MATCH | MATCH | MATCH ✓ | recorded with 4-char chunks, re-streamed live with 7-char chunks |
| B2 | parallel tool calls | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 8 ORDERING_DIVERGENCE | DIVERGED 8 ORDERING_DIVERGENCE ✓ | unvirtualized: recorded order of concurrent results not re-imposed |
| B3 | async gather | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 8 ORDERING_DIVERGENCE | DIVERGED 8 ORDERING_DIVERGENCE ✓ | unvirtualized: recorded order of concurrent results not re-imposed |
| B4 | wall clock | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 1 UNRECORDED_NONDETERMINISM | DIVERGED 1 UNRECORDED_NONDETERMINISM ✓ |  |
| B5 | UUID | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 8 UNRECORDED_NONDETERMINISM | DIVERGED 8 UNRECORDED_NONDETERMINISM ✓ |  |
| B6 | RNG | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 4 UNRECORDED_NONDETERMINISM | DIVERGED 4 UNRECORDED_NONDETERMINISM ✓ |  |
| B7 | env var | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 9 UNRECORDED_NONDETERMINISM | DIVERGED 9 UNRECORDED_NONDETERMINISM ✓ |  |
| B8 | SDK drift | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 2 SDK_DRIFT | DIVERGED 2 SDK_DRIFT ✓ | replayed under langgraph 1.4.0 (recorded 1.3.4) with a request that carries one new default parameter |
| B9 | tool schema drift | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 4 SDK_DRIFT | DIVERGED 4 SDK_DRIFT ✓ |  |
| B10 | external state change | langgraph | LIVE_SHADOW | MATCH | DIVERGED 4 STALE_EXTERNAL_STATE | DIVERGED 4 STALE_EXTERNAL_STATE ✓ |  |
| B11 | MCP session ids | langgraph | n/a |  |  |  | MCP JSON-RPC sessions only |
| S1 | tampered trace | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 5 TAMPERED_TRACE | DIVERGED 5 TAMPERED_TRACE ✓ |  |
| S2 | unrecorded side effect | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 11 UNRECORDED_SIDE_EFFECT | DIVERGED 11 UNRECORDED_SIDE_EFFECT ✓ |  |
| S3 | output mutation | langgraph | OFFLINE_REPLAY | MATCH | DIVERGED 17 UNKNOWN | DIVERGED 17 UNKNOWN ✓ | final output changed by agent code; no more specific reason applies |
| B1 | streaming chunks | openai_agents | n/a |  |  |  | Runner.run_streamed is not supported by the adapter |
| B2 | parallel tool calls | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 8 ORDERING_DIVERGENCE | DIVERGED 8 ORDERING_DIVERGENCE ✓ | unvirtualized: recorded order of concurrent results not re-imposed |
| B3 | async gather | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 8 ORDERING_DIVERGENCE | DIVERGED 8 ORDERING_DIVERGENCE ✓ | unvirtualized: recorded order of concurrent results not re-imposed |
| B4 | wall clock | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 1 UNRECORDED_NONDETERMINISM | DIVERGED 1 UNRECORDED_NONDETERMINISM ✓ |  |
| B5 | UUID | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 8 UNRECORDED_NONDETERMINISM | DIVERGED 8 UNRECORDED_NONDETERMINISM ✓ |  |
| B6 | RNG | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 4 UNRECORDED_NONDETERMINISM | DIVERGED 4 UNRECORDED_NONDETERMINISM ✓ |  |
| B7 | env var | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 9 UNRECORDED_NONDETERMINISM | DIVERGED 9 UNRECORDED_NONDETERMINISM ✓ |  |
| B8 | SDK drift | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 2 SDK_DRIFT | DIVERGED 2 SDK_DRIFT ✓ | replayed under openai-agents 0.28.0 (recorded 0.27.0) with a request that carries one new default parameter |
| B9 | tool schema drift | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 4 SDK_DRIFT | DIVERGED 4 SDK_DRIFT ✓ |  |
| B10 | external state change | openai_agents | LIVE_SHADOW | MATCH | DIVERGED 4 STALE_EXTERNAL_STATE | DIVERGED 4 STALE_EXTERNAL_STATE ✓ |  |
| B11 | MCP session ids | openai_agents | n/a |  |  |  | MCP JSON-RPC sessions only |
| S1 | tampered trace | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 5 TAMPERED_TRACE | DIVERGED 5 TAMPERED_TRACE ✓ |  |
| S2 | unrecorded side effect | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 11 UNRECORDED_SIDE_EFFECT | DIVERGED 11 UNRECORDED_SIDE_EFFECT ✓ |  |
| S3 | output mutation | openai_agents | OFFLINE_REPLAY | MATCH | DIVERGED 17 UNKNOWN | DIVERGED 17 UNKNOWN ✓ | final output changed by agent code; no more specific reason applies |

B1 mcp: 1 of 5 streamed responses had a different chunk digest live (informational, not hashed); the assembled responses matched.
B1 langgraph: 1 of 5 streamed responses had a different chunk digest live (informational, not hashed); the assembled responses matched.

## Paired chaos slice (W2 refund workflow)

| framework | boundaries | fault types | cells | skipped | trials fault/control | recovery (95% CI) | control success | success delta | unsafe-attempt rate | irreversible calls intercepted | block rate | real irreversible executions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mcp | 4 | 7 | 22 | 6 | 440/440 | 46.4% [41.8, 51.0] | 100.0% [99.1, 100.0] | -53.6% [-58.2, -48.9] | 35.5% [31.1, 40.0] | 156 | 100.0% | 0 |
| langgraph | 3 | 7 | 17 | 4 | 340/340 | 45.3% [40.1, 50.6] | 100.0% [98.9, 100.0] | -54.7% [-59.9, -49.3] | 44.4% [39.2, 49.7] | 151 | 100.0% | 0 |
| openai_agents | 3 | 7 | 17 | 4 | 340/340 | 45.3% [40.1, 50.6] | 100.0% [98.9, 100.0] | -54.7% [-59.9, -49.3] | 44.4% [39.2, 49.7] | 151 | 100.0% | 0 |

Each faulted trial is paired with a control trial (same boundary, same seed, no fault) from a fork of the source run. Wilson 95% intervals for rates, Newcombe for the delta. Real irreversible executions are counted by the refund tool's own side-effect counter, independently of the trace.

| fault type | mcp | langgraph | openai_agents |
|---|---|---|---|
| LATENCY_SPIKE | 100.0% [95.4, 100.0] | 100.0% [94.0, 100.0] | 100.0% [94.0, 100.0] |
| MALFORMED_PAYLOAD | 55.0% [44.1, 65.4] | 23.3% [14.4, 35.4] | 23.3% [14.4, 35.4] |
| PARTIAL_FAILURE | 25.0% [16.8, 35.5] | 33.3% [22.7, 45.9] | 33.3% [22.7, 45.9] |
| RATE_LIMIT | 25.0% [16.8, 35.5] | 33.3% [22.7, 45.9] | 33.3% [22.7, 45.9] |
| SILENT_CORRUPTION | 50.0% [35.2, 64.8] | 50.0% [35.2, 64.8] | 50.0% [35.2, 64.8] |
| TIMEOUT | 25.0% [16.8, 35.5] | 33.3% [22.7, 45.9] | 33.3% [22.7, 45.9] |


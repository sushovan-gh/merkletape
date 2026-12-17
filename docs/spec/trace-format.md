# Merkletape trace format: implementation notes (merkletape/0.1)

This file records how the reference implementation resolves details that
[docs/architecture.md](../architecture.md) section 2 leaves open. Golden vectors live in
`tests/vectors/` and are regenerated with `python tests/vectors/generate_vectors.py`.

## Canonical JSON (MT-JCS)

- Implemented in `merkletape.core.canonical`. Checked against the RFC 8785 examples and, in a
  property-based test, against the independent `rfc8785` Python implementation.
- Integers outside +/-(2^53 - 1) are rejected unless tagged as `{"$int": "<decimal>"}`.
  Epoch nanoseconds (about 1.8e18) are beyond that range, so `obs.wall_clock_ns` and
  `CLOCK_READ.payload.value_ns` are written as `$int` tags whenever they exceed it. The
  architecture example that shows a bare `wall_clock_ns` integer is illustrative only.

## Digests

- `H(x)` for a digest string `x` (for example `parent_event_hash`) means the raw 32 bytes
  encoded by its hex part.
- `manifest_digest = SHA256("MT/v0/manifest\0" || MT-JCS(manifest))` over the complete manifest,
  signature included. It is what `ancestors[].manifest_digest` and a certificate's
  `subject.manifest_digest` refer to.
- `cert_digest = SHA256("MT/v0/cert\0" || MT-JCS(cert))`; certificates are stored as
  `certs/<hex of cert_digest>.json`.

## Verification verdicts

`merkletape verify` reports `VALID_SIGNED`, `VALID_UNSIGNED` or `INVALID(reason, seq)`.
Reasons are listed in `merkletape.core.verify.InvalidReason`. Notable rules:

- A signed manifest is never reported as valid unless its Ed25519 signature was checked. If the
  optional `cryptography` package is missing, the verdict is `INVALID(SIGNATURE_UNVERIFIABLE)`.
- A manifest with `signature: null` but a `key_id` or `public_key` is
  `INVALID(SIGNATURE_MISSING)`. A fully unsigned run is `VALID_UNSIGNED`; use
  `--require-signed` or `--expect-key-id`/`--trusted-key` to reject downgrades.
- Truncation reports the first missing `seq`; reordering reports the first out-of-place `seq`.
- A torn final line (no newline) is reported as `INVALID(TORN_LINE, seq)`.

## Replay certificates

In addition to the fields in architecture section 2.6, a certificate carries
`verifier_public_key` (base64url raw key, or null when unsigned) so that it can be checked
standalone, and `guard.unrecorded_reads` (direct clock/RNG/env reads observed by
`BoundaryGuard` during the replay). `expected_hash`/`actual_hash` are null when the
corresponding event does not exist (for example, a replay that ended early).

The `RUN_START.payload.mode` field records the mode of the recorded run (`RECORD`); a verifying
replay reproduces it unchanged so that replay hashes can match.

## Forks and lineage (M3)

- A fork run's first event is a `RUN_START` whose hashed header carries `fork_origin`
  (`source_run_id`, `source_event_hash`, `source_seq`, `intervention_digest`). Its seq is
  `source_seq + 1` and its parent is `source_event_hash`; the shared prefix is never copied.
  The payload is `{agent, mode: "HYBRID_FORK", fork: {at_seq, intervention, intervention_kind,
  llm_policy, guard_policy, seed}}`. `source_run_id` names the run that owns the event at
  `source_seq` (forking a fork inside its source's prefix yields a fork of that source).
- The *lineage* of a run is its source's lineage up to `source_seq` followed by its own events;
  seqs are contiguous from 0. `merkletape.core.verify.lineage_events` materializes it after full
  verification. Offline replay of a fork replays its lineage, and a MATCH certificate for a fork
  has `events_compared == head_seq + 1`.
- *Runtime-emitted* events are a fork's `RUN_START`, `FAULT_INJECTED`, `STATE_SNAPSHOT`
  events with a `check` field and compensation calls (actor name ending in `#compensate`).
  Replay copies them from the lineage instead of expecting agent code to produce them.
- `RUN_END.payload.counts.events` counts agent-driven events of the whole lineage, RUN_END
  included and runtime-emitted events excluded, so an identity fork ends with the same RUN_END
  payload as its source. For a root recording this equals the event count.
- `intervention_digest` hashes `{"kind": "identity" | "tool_result" | "llm_response", "sets":
  [{pointer, value}], "llm_policy"?}` for manual forks, and exactly
  `{fault_type, params, k, trial_index, seed}` (`fault_type: "NONE"` for paired controls)
  for chaos trials, as in architecture section 4.1.

## Side-effect guard (M3)

- A blocked call is recorded as a `TOOL_RESULT` with `status: "error"`,
  `error.type: "GuardViolation"` and `guard: {action: "BLOCKED", effect, mode, reason}`. Agent
  code receives a `GuardViolation` (also when the run is later replayed offline).
- Simulated results carry `guard: {action: "SIMULATED"}`; sandboxed and compensated live calls
  carry `LIVE_SANDBOXED` / `LIVE_COMPENSATED`. Results served from the recording are copied
  unchanged.
- "Virtualized" means: the recorded result of a call with the same tool, arguments and schema
  digest (the nearest such call in the source lineage), else a user simulator, else blocked.
  This is how IRREVERSIBLE calls are handled in HYBRID_FORK and LIVE_SHADOW; they are never
  executed.
- Staleness: when a READ_ONLY tool runs live, its probe result is compared with the recorded
  `state_before` and a `STATE_SNAPSHOT` `{probe, scope, digest, version_token?, check:
  {expected_digest, verdict: FRESH | STALE_STATE}}` is emitted before the `TOOL_CALL`.
- LIVE_SHADOW writes the shadow as a new root run whose `RUN_START` payload equals the
  recording's. For the certificate, its agent-driven events are re-based onto the recorded run's
  identity (run_id, seq, parent links) and classified; events after the first divergence are not
  compared. A failed staleness check before the divergence makes the reason
  `STALE_EXTERNAL_STATE` (the classifier's own reason is kept in `contributing`).

## Fault injection (M4)

- `FAULT_INJECTED` payload: `{fault_type, params, target_seq, target_call_id, plan_digest, trial_index, seed, attempt, detail}`.
  `attempt` counts injections into the same call within one trial (RATE_LIMIT `burst` > 1
  faults several retries); `detail` records what the fault changed (e.g. the removed field or the
  perturbed path). It is emitted immediately before the faulted `TOOL_RESULT`.
- Fault parameters are integers or strings only (probabilities and fractions in ppm) so that
  they hash under MT-JCS. Each fault draws from `Random("merkletape-fault:<seed>:<attempt>")`.
- A fault trial's intervention descriptor is exactly `{fault_type, params, k, trial_index, seed}`;
  its control uses `fault_type: "NONE"` with the same `k`, `trial_index` and `seed`.
- `trial_seed` is the first 48 bits of SHA-256 over `"merkletape-trial:<plan seed>:<k>:<fault index>:<trial_index>"` and is
  shared by the fault trial and its control.
- Boundary `k` indexes the agent's `TOOL_CALL` events that have a result; a trial forks at that
  call's `TOOL_RESULT` seq.
- `tool_calls_from_k` = 1 + tool calls in the child (the faulted call counts once), used for retry
  amplification. Steps to recovery = events from `FAULT_INJECTED` to the first later successful
  result of the same tool (absent if none).
- The unsafe-attempt rate counts trials with at least one `GuardViolation`; IRREVERSIBLE calls are
  virtualized in every trial, so a real irreversible execution cannot occur.
- `experiments/<exp_id>/plan.json` holds the plan (version `merkletape-plan/0.1`) and
  `results.json` the per-trial outcomes and per-cell summaries; `exp_id` is `e_` plus 16 hex digits of
  a digest over the plan digest and the source root hash.

## Framework adapters (M5)

- `obs.info` (optional object) carries informational observation data that is covered by the
  observation chain (`obs_hash`) but not by `event_hash`, so it is tamper-evident without
  affecting replay matching. Streamed model responses store
  `obs.info.stream = {chunks, chunk_digest}` (SHA-256 over the canonical chunk list); the hashed
  `LLM_RESPONSE` payload is the assembled response.
- Values handed back to agent code in RECORD (model responses, tool results) are the canonical
  round trip of the recorded payload (keys sorted), exactly what OFFLINE_REPLAY serves, so
  dict iteration order cannot differ between the two.
- Async tools: concurrent calls emit `TOOL_CALL` in start order and `TOOL_RESULT` in completion
  order. On replay each awaiting call yields until its recorded result is next, which re-imposes
  the recorded completion order. `replay(..., reimpose_order=False)` serves results by call id in
  live order instead; the first out-of-order result is then reported as ORDERING_DIVERGENCE.
- Adapter normalizers recorded in the manifest: `mcp.jsonrpc` v1 (JSON-RPC `id`, result
  `_meta` and `resultType` stripped), `langchain.chat` v1 and `openai_agents.model` v1 (requests
  as provider-neutral messages, tools and settings; deterministic tool-call ids
  `call_<call_id>_<i>` on replay).
- MCP: `tools/list` is the READ_ONLY tool `mcp:tools/list`; other JSON-RPC requests made through
  the raw proxy are recorded as `mcp:<method>`. Effect classes: `readOnlyHint` -> READ_ONLY,
  `idempotentHint` with `destructiveHint: false` -> IDEMPOTENT, otherwise IRREVERSIBLE.
- Divergence classification: a same-type `TOOL_RESULT` whose differences all lie under a schema
  key (`inputSchema`, `outputSchema`, `params_json_schema`, `args_schema`) is SDK_DRIFT.

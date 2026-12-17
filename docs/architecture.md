# Merkletape: Architecture and Trace Specification (Phase 1)

**Status:** Draft v0.1 (Phase 1 design). **Author:** Sushovan Mandal, Independent Researcher.
**Spec version:** `merkletape/0.1`. Key words MUST, SHOULD and MAY are used as in RFC 2119.

Merkletape records the non-deterministic boundary of a tool-using LLM agent (model calls, tool calls, clock/RNG reads, and external state) into a tamper-evident, branch-aware Merkle DAG. It replays runs deterministically, forks them at any step, checks that replays and forks are safe with respect to real-world side effects, and runs controlled fault-injection experiments with statistical reporting.

---

## 0. Scope and positioning

Merkletape's contributions, ordered by novelty (see `notes/prior-work-survey.md` §8 for the code-level comparison with tracefork and stepback):

1. **Side-effect safety contract + staleness detection (C1).** Every tool carries an effect class. Replay and fork modes enforce a guard matrix so irreversible effects are never re-executed, and recorded external-state hashes detect stale worlds.
2. **Cross-framework replay-fidelity benchmark (C2).** Measures recording overhead, exact-match fidelity and a structured replay-breaker suite across LangGraph, the OpenAI Agents SDK and raw MCP.
3. **Resilience measurement under tool-boundary faults (C3).** An infrastructure fault taxonomy is injected after an identical replayed prefix, with paired no-fault controls and confidence intervals.
4. **Verifiable substrate (C4).** A per-event hash chain with fork origins embedded in the hashed header, an Ed25519-signed run manifest, and a signed Replay Certificate that names the first divergent event and a typed reason.

Non-goals for v0.x: multi-process / distributed agent replay, kernel-level sandboxing (Merkletape integrates with sandboxes; it does not build one), and model-quality evaluation.

---

## 1. System overview and design principles

### 1.1 Components

```text
             +---------------------- user agent code -----------------------+
             |  LangGraph graph | OpenAI Agents SDK agent | raw MCP client  |
             +-------+-------------------+-------------------+---------------+
                     |  adapters (merkletape.adapters.*)     |
             +-------v---------------------------------------v---------------+
             |                Boundary API (merkletape.api)                  |
             |  llm proxy · @tool decorator · mcp proxy · mt.clock/rng/uuid  |
             +-------+-------------------+-------------------+---------------+
                     |                   |                   |
        +------------v---+   +-----------v--------+   +------v-------------+
        |   Recorder     |   |  Replay/Fork       |   |  Chaos Engine      |
        | (record mode)  |   |  Engine + Guard    |   |  (fault plans,     |
        |                |   |  (C1 enforcement)  |   |   experiment runner)|
        +------------+---+   +-----------+--------+   +------+-------------+
                     |                   |                   |
             +-------v-------------------v-------------------v---------------+
             |  Trace Core: canonical JSON · event hashing · DAG · manifest  |
             |  signing (Ed25519) · certificates · .mtape store + index      |
             +---------------------------------------------------------------+
                     |                                  |
               `merkletape verify / diff`         `merkletape bench`
```

### 1.2 Design principles

- **P1 – Minimal trusted core.** `merkletape.core` depends on the Python 3.11+ stdlib only (`hashlib`, `json`, `sqlite3`, `zipfile`). Ed25519 needs the optional extra `merkletape[sign]` (`cryptography`). Without it, manifests are written with an explicit `"signature": null` and `verify` reports `UNSIGNED`. Nothing is ever silently treated as signed.
- **P2 – Record the boundary, not the world.** Only values that cross the agent's non-deterministic boundary are recorded: model I/O, tool I/O, clock/RNG/UUID/env reads, and digests of external state. Deterministic agent code is re-executed, not recorded.
- **P3 – Semantic events, normalized payloads.** Payloads are normalized, provider-neutral JSON (messages, tool calls, results). Raw wire bytes MAY be attached as content-addressed blobs for forensic use, but hashes are defined over the canonical normalized form. This makes fidelity comparable across frameworks.
- **P4 – Fail safe.** An unknown tool's effect class defaults to `IRREVERSIBLE`. Any unrecorded boundary crossing during offline replay is a hard error, never a silent live call.
- **P5 – Determinism vs. observation split.** Fields that cannot be identical across a faithful replay (recording wall-clock time, measured latency, host info) are kept out of `event_hash` and committed separately (§2.4). Without this split, replay hashes could never match.
- **P6 – Adapters are thin.** An adapter only maps framework objects to the Boundary API. All hashing, guarding and fault logic lives in the core and is identical across frameworks, which is what makes C2's comparison fair.
- **P7 – Honest outputs.** Every certificate, report and benchmark result states its verdict, strength and scope explicitly. Missing evidence is reported as missing.

### 1.3 Boundary API (framework-agnostic)

```python
import merkletape as mt
from merkletape import Effect

with mt.record("runs/refund.mtape", signing_key=mt.keys.load("~/.merkletape/id_ed25519")) as rec:
    llm = rec.wrap_llm(openai_client)              # OpenAI-compatible proxy; others via adapters

    @rec.tool(effect=Effect.READ_ONLY, state_probe=crm_customer_version)
    def get_customer(customer_id: str) -> dict: ...

    @rec.tool(effect=Effect.IRREVERSIBLE, state_probe=ledger_version)
    def issue_refund(customer_id: str, amount_cents: int) -> dict: ...

    now = mt.clock.now_ns()                         # recorded as CLOCK_READ
    token = mt.uuid4()                              # recorded as RNG_SAMPLE
    run_agent(llm, tools=[get_customer, issue_refund])
```

- `rec.wrap_llm(client)` returns a proxy that intercepts model calls (sync, async, streaming).
- `@rec.tool(effect=..., state_probe=..., compensator=..., schema=...)` wraps any Python callable.
- `mt.clock`, `mt.rng`, `mt.uuid4()`, `mt.env(name)` are the virtualized nondeterminism sources. An opt-in `mt.BoundaryGuard` patches `time.time`, `random.random`, `uuid.uuid4` and `os.environ.get` to either record (lenient) or raise (strict) on direct use.

### 1.4 Adapters

| Adapter | LLM interception | Tool interception | Effect-class source |
|---|---|---|---|
| `merkletape.adapters.langgraph` | wrap the chat-model object bound to nodes (substitution-capable; callbacks alone are observational and cannot serve recorded outputs) | wrap tools passed to the tool node | explicit `effect=` per tool, else `IRREVERSIBLE` |
| `merkletape.adapters.openai_agents` | implement the SDK's model-provider interface as a recording/replaying provider | wrap function tools | explicit, else `IRREVERSIBLE` |
| `merkletape.adapters.mcp` | n/a (client side) | proxy `ClientSession.call_tool` / JSON-RPC `tools/call`; JSON-RPC `id` excluded from hashes | MCP tool annotations as **hints** (`readOnlyHint` → `READ_ONLY`; `idempotentHint` and not destructive → `IDEMPOTENT`; else `IRREVERSIBLE`). Server annotations are untrusted, so a local policy file can override them. |

Each adapter declares the exact framework version range it was tested against. That version is recorded in `environment_fingerprint` and is what `SDK_DRIFT` is detected from.

---

## 2. Branch-aware Merkle DAG trace schema

### 2.1 Canonical serialization (MT-JCS)

All hashed and signed objects are serialized with **RFC 8785 (JSON Canonicalization Scheme)**, restricted to the profile below so the same object hashes identically on any machine and in any language.

1. **Encoding:** UTF-8, no BOM. Strings MUST be valid Unicode scalar sequences; lone surrogates are rejected. No Unicode normalization is applied (consistent with RFC 8785); producers that need NFC MUST apply it before recording.
2. **Object keys:** sorted by UTF-16 code units, as RFC 8785 specifies (this differs from Python's default code-point sort for non-BMP characters). Duplicate keys are rejected on parse.
3. **Whitespace:** none.
4. **Numbers:**
   - Integers MUST lie in ±(2^53 − 1). Larger integers MUST be encoded as tagged strings: `{"$int": "<decimal>"}`.
   - Non-integral numbers are serialized with the ECMAScript `Number.prototype.toString` algorithm required by RFC 8785. The reference implementation MUST pass the RFC's number-serialization examples plus a property-based cross-check against an independent JCS implementation.
   - `NaN`, `Infinity` and `-0` are rejected (`-0` is normalized to `0` only if the producer opts in explicitly).
   - **Header fields never contain floats.** Durations and timestamps are integer nanoseconds; probabilities in fault plans are integer parts-per-million.
5. **Binary data:** `{"$bytes": "<base64url, no padding>"}`. Blobs over 64 KiB SHOULD be externalized as `{"$blob": "sha256:<hex>", "size": n, "media_type": "..."}` (§2.7).
6. **Disallowed:** Python-specific types (tuples, sets, datetimes, Decimals) MUST be converted by the adapter into the JSON forms above before hashing. Unknown types raise `CanonicalizationError`; there is no `repr()` fallback.
7. **Hash function:** SHA-256. Digests are written as `"sha256:<64 lowercase hex>"`. In concatenations below, `H(x)` means the raw 32-byte digest.

Domain-separation tags (ASCII, NUL-terminated) prefix every hash input so that a digest of one kind can never be confused with another:

| Tag | Used for |
|---|---|
| `MT/v0/payload\0` | payload digests |
| `MT/v0/event\0` | event hashes |
| `MT/v0/obs\0` | observation-chain links |
| `MT/v0/manifest\0` | the manifest signing input |
| `MT/v0/cert\0` | the certificate signing input |
| `MT/v0/intervention\0` | intervention digests |
| `MT/v0/state\0` | external-state digests |

### 2.2 Event envelope

Each line of `events.jsonl` is one canonical envelope:

```json
{
  "schema_version": "merkletape/0.1",
  "event_id": "r_6f1c.../42",
  "run_id": "r_6f1c9a0e4b7d4f2a",
  "seq": 42,
  "event_type": "TOOL_RESULT",
  "parent_event_hash": "sha256:...",
  "causal_refs": ["sha256:<hash of matching TOOL_CALL>"],
  "fork_origin": null,
  "actor": {"component": "tool", "name": "issue_refund", "call_id": "c_0007"},
  "side_effect_class": "IRREVERSIBLE",
  "payload_digest": "sha256:...",
  "payload": { "...": "normalized, event-type specific" },
  "event_hash": "sha256:...",
  "obs": {"wall_clock_ns": 1797537362000000000, "monotonic_ns": 81234567890, "duration_ns": 4100000, "obs_hash": "sha256:..."}
}
```

| Field | Type | Hashed? | Rule |
|---|---|---|---|
| `schema_version` | string | header | `merkletape/<major>.<minor>` |
| `event_id` | string | header | deterministic: `"{run_id}/{seq}"` (no random UUIDs, which would break replay equality) |
| `run_id` | string | header | random 64-bit hex with `r_` prefix, chosen at `RUN_START` and **inherited** by a verifying replay. Forks get a new `run_id`. |
| `seq` | int | header | 0-based, gap-free, strictly increasing within a run. For forks, `seq` continues from `source.seq + 1`. |
| `event_type` | enum | header | see §2.3 |
| `parent_event_hash` | digest | link | previous event in this run's total order. For `RUN_START` of a root run: `sha256:` followed by 64 zeros. For a fork's first event: the `source_event_hash`. |
| `causal_refs` | digest[] | header | sorted list of logically causing events (for example `TOOL_RESULT` → its `TOOL_CALL`, `LLM_RESPONSE` → its `LLM_REQUEST`). Used for parallel calls and diffs. |
| `fork_origin` | object/null | header | `{source_run_id, source_event_hash, source_seq, intervention_digest}`. Non-null only on a fork's `RUN_START`. |
| `actor` | object | header | component (`llm` / `tool` / `runtime` / `chaos`), name, and deterministic `call_id` (a per-run counter, not provider ids) |
| `side_effect_class` | enum/null | header | required on `TOOL_CALL` and `TOOL_RESULT`; null otherwise |
| `payload_digest` | digest | link | `H("MT/v0/payload\0" ‖ MT-JCS(payload))` |
| `payload` | object | via digest | MAY be redacted (replaced by `{"$redacted": true}`) without breaking the chain; a redacted event is verifiable but not replayable |
| `event_hash` | digest | output | see below |
| `obs` | object | **no** | observational metadata (§2.4) |

**Event hash.**

```text
canonical_header = MT-JCS(envelope minus {payload, payload_digest, parent_event_hash, event_hash, obs})
event_hash       = SHA256( "MT/v0/event\0" ‖ canonical_header ‖ H(parent_event_hash) ‖ H(payload_digest) )
```

Because `fork_origin` is in `canonical_header` and the fork's first `parent_event_hash` equals `source_event_hash`, **fork lineage is committed in the hash chain itself**. Verifying any fork walks back into its source run's prefix, using a public key only.

**DAG structure.** Nodes are events. Edges are (a) `parent_event_hash` (total order within a run), (b) `causal_refs` (intra-run causality), and (c) fork edges. A fork stores **no copy** of the shared prefix: it references the source run by hash. A bundle containing a fork MUST contain (or reference by content address) every ancestor run back to a root.

### 2.3 Event types and payloads

| `event_type` | Payload (normalized) | Notes |
|---|---|---|
| `RUN_START` | `{agent: {name, entrypoint, code_digest?}, config_digest, task_input, adapter, mode}` | `code_digest` = optional hash of agent source files, for drift attribution |
| `LLM_REQUEST` | `{provider, model, params: {temperature_ppm, top_p_ppm, max_tokens, seed?, tools_schema_digest}, messages, request_options_digest}` | volatile fields (auth, idempotency keys, request ids) are stripped by a per-provider normalizer; the list of stripped fields is itself recorded in the manifest |
| `LLM_RESPONSE` | `{finish_reason, message: {role, content_parts[], tool_calls[]}, usage, stream: {chunk_count, chunk_digests[]}?, provider_response_id_digest?}` | streaming: the concatenated canonical message is hashed; chunk digests are kept for the streaming-breaker diagnostics |
| `TOOL_CALL` | `{tool, args, tool_schema_digest, state_before: {probe, digest, version_token?}?, idempotency_key?}` | |
| `TOOL_RESULT` | `{status: ok/error, result?, error?: {type, message, http_status?}, state_after?: {probe, digest, version_token?}}` | |
| `STATE_SNAPSHOT` | `{probe, scope, digest, version_token?, content?/$blob?, check?: {expected_digest, verdict: FRESH/STALE_STATE}}` | explicit snapshots and staleness checks |
| `CLOCK_READ` | `{source: wall/monotonic, value_ns}` | the value the agent observed (this is what is replayed) |
| `RNG_SAMPLE` | `{kind: uuid4/random/randbytes/seed, value}` | |
| `FAULT_INJECTED` | `{fault_type, params, target_seq, target_call_id, plan_digest, trial_index, seed}` | emitted immediately before the faulted `TOOL_RESULT` |
| `RUN_END` | `{status: success/failure/error/aborted, output?, oracle?: {name, verdict, score_ppm}, counts: {events, llm_calls, tool_calls}}` | |

Optional `ENV_READ` (env var reads) is folded into `RNG_SAMPLE` with `kind: "env"` in v0.1 to keep the enum fixed as specified.

### 2.4 Observation chain (timing and host data)

Fields such as `wall_clock_ns`, `monotonic_ns` and `duration_ns` are needed for overhead benchmarks and audits but legitimately differ between a recording and a faithful replay. They live in `obs`, which has its own chain:

```text
obs_hash_i = SHA256("MT/v0/obs\0" ‖ H(event_hash_i) ‖ MT-JCS(obs_i minus obs_hash) ‖ H(obs_hash_{i-1}))
```

The manifest signs both heads (`root_hash` and `obs_root_hash`). So timing data is tamper-evident, but replay equality is defined only over `event_hash`. Time values the **agent actually read** are never in `obs`; they are `CLOCK_READ` payloads and are replayed exactly.

### 2.5 Run manifest and signature

`manifest.json` is written at `RUN_END` (and as an unsigned checkpoint every N events, so a crashed run can still be verified up to its last checkpoint):

```json
{
  "schema_version": "merkletape/0.1",
  "run_id": "r_6f1c9a0e4b7d4f2a",
  "fork_origin": null,
  "event_count": 57,
  "head_seq": 56,
  "root_hash": "sha256:<event_hash of last event>",
  "obs_root_hash": "sha256:...",
  "first_event_hash": "sha256:...",
  "ancestors": [{"run_id": "...", "root_hash": "...", "manifest_digest": "..."}],
  "canonicalization": "MT-JCS/RFC8785",
  "hash_alg": "sha256",
  "normalizers": {"openai.chat": {"version": "1", "stripped_fields": ["user", "metadata.request_id"]}},
  "environment_fingerprint": {
    "python": "3.12.4", "platform": "linux-x86_64", "merkletape": "0.1.0",
    "packages": {"langgraph": "x.y.z", "openai": "x.y.z", "mcp": "x.y.z"},
    "adapter": "langgraph", "adapter_version": "0.1.0",
    "tool_schemas_digest": "sha256:...", "agent_code_digest": "sha256:..."
  },
  "effect_policy_digest": "sha256:...",
  "key_id": "ed25519:<first 16 hex of SHA256(raw public key)>",
  "public_key": "<base64url raw 32-byte Ed25519 key>",
  "signature": "<base64url Ed25519 signature>"
}
```

- **Signing input:** `"MT/v0/manifest\0" ‖ MT-JCS(manifest minus {signature})`. The `root_hash` is the head of the event chain; it commits to every event, payload and (for forks) the entire ancestry.
- `ancestors` lists every run reachable through `fork_origin` edges, so a verifier knows which manifests must be present.
- **Verification (`merkletape verify`):** (1) re-canonicalize and re-hash every payload and event, (2) check `seq` continuity and every parent link, (3) recompute both heads, (4) check the signature, (5) recurse into ancestors and check that `source_event_hash` exists in the source run at `source_seq`. Verdicts: `VALID_SIGNED`, `VALID_UNSIGNED`, `INVALID(reason, seq)`.
- **Key handling:** keys are user-held files (`merkletape keys gen`). Key rotation is supported by allowing a new key to sign a statement that endorses it. Revocation and transparency logs are out of scope for v0.1.

### 2.6 Verifiable Replay Certificate

A replay produces a certificate, signed by the **verifier's** key (which may differ from the recorder's):

```json
{
  "cert_version": "merkletape-cert/0.1",
  "subject": {"run_id": "r_6f1c...", "root_hash": "sha256:...", "manifest_digest": "sha256:...", "recorder_key_id": "ed25519:..."},
  "replay": {"mode": "OFFLINE_REPLAY", "environment_fingerprint": {"...": "..."}, "events_compared": 57, "replay_head_hash": "sha256:..."},
  "verdict": "MATCH",
  "divergence": null,
  "guard": {"violations": 0, "stale_state_flags": 0},
  "issued_at_ns": 1797537400000000000,
  "verifier_key_id": "ed25519:...",
  "signature": "..."
}
```

When `verdict` is `DIVERGED`:

```json
"divergence": {
  "first_divergent_seq": 23,
  "expected_hash": "sha256:...", "actual_hash": "sha256:...",
  "expected_event_type": "TOOL_CALL", "actual_event_type": "TOOL_CALL",
  "field_diffs": [{"pointer": "/payload/args/amount_cents", "expected_digest": "sha256:...", "actual_digest": "sha256:..."}],
  "divergence_reason": "NON_DETERMINISTIC_TOOL_ARGS",
  "contributing": ["UNRECORDED_NONDETERMINISM"],
  "matched_prefix_hash": "sha256:<event_hash at seq 22>"
}
```

- `MATCH` requires every replayed `event_hash` to equal the recorded one **and** the replay head to equal `root_hash`. Under P7, `MATCH` cannot be constructed otherwise (it is enforced in the constructor and re-checked by `verify-cert`).
- **Divergence reasons** are assigned by deterministic rules, evaluated in this order:

| Reason | Rule |
|---|---|
| `TAMPERED_TRACE` | recorded chain fails verification before replay starts |
| `SCHEMA_VERSION_MISMATCH` | unsupported `schema_version` or normalizer version |
| `SDK_DRIFT` | `environment_fingerprint.packages` differs for the adapter's framework or provider SDK **and** the first diff is in an `LLM_REQUEST` / `TOOL_CALL` structural field (not values) |
| `UNRECORDED_NONDETERMINISM` | diff traced to a clock/RNG/env value that did not flow through `mt.*` (detected by `BoundaryGuard` or by the actual event being an unexpected extra read) |
| `ORDERING_DIVERGENCE` | same multiset of events within a parallel group, different order |
| `NON_DETERMINISTIC_TOOL_ARGS` | first diff is `TOOL_CALL.payload.args` with all earlier events matching |
| `NON_DETERMINISTIC_LLM_REQUEST` | first diff is `LLM_REQUEST.payload.messages/params` |
| `STALE_EXTERNAL_STATE` | a `STATE_SNAPSHOT` check or a live `state_before` digest differs from the recording (hybrid and shadow modes) |
| `UNRECORDED_SIDE_EFFECT` | the replayed agent attempted a tool or model call with no recorded counterpart (extra event) |
| `MISSING_EVENT` | the replay ended, or skipped an event, before the recorded head |
| `UNKNOWN` | none of the above; `field_diffs` still reported |

- **Signing input:** `"MT/v0/cert\0" ‖ MT-JCS(cert minus {signature})`. Certificates are stored in `certs/` inside the bundle and can be checked standalone against the bundle (`merkletape verify-cert`).

### 2.7 Storage format: `.mtape` bundle

Directory form (canonical):

```text
refund.mtape/
  MTAPE                      # magic + spec version, one line
  runs/<run_id>/events.jsonl # append-only, one MT-JCS envelope per line, fsync per checkpoint
  runs/<run_id>/manifest.json
  blobs/sha256/ab/cdef...    # content-addressed payload blobs (dedup across runs/forks)
  certs/<cert_digest>.json
  experiments/<exp_id>/plan.json, results.json
  index.sqlite               # derived, NOT authoritative; rebuildable with "merkletape reindex"
```

- **Single-file form:** a ZIP archive with deterministic member order (lexicographic), fixed timestamps (1980-01-01), and STORED (uncompressed) JSONL for streaming reads. Blobs MAY be DEFLATE-compressed. `merkletape pack/unpack` convert between forms; the bytes of a pack are reproducible.
- **Append-only discipline:** the recorder only appends; a crash leaves a valid prefix. A torn final line is detected and truncated at open, then reported.
- **Index:** tables `events(run_id, seq, event_hash, event_type, actor_name, call_id, side_effect_class, byte_offset)`, `runs(run_id, parent_run_id, fork_seq, root_hash, status)` and `forks(child_run_id, source_event_hash, intervention_digest)`. It enables O(log n) lookup for `fork --at`, `diff` and experiment aggregation. Integrity never depends on the index.

---

## 3. Side-effect safety contract and staleness detection (C1)

### 3.1 Effect classes

| Class | Meaning | Example |
|---|---|---|
| `READ_ONLY` | no externally observable state change | search, get_customer |
| `IDEMPOTENT` | repeated execution with the same idempotency key/args yields the same external state | PUT config value, upsert by key |
| `REVERSIBLE` | changes state, and a registered **compensator** can undo it | create draft, add label, reserve inventory |
| `IRREVERSIBLE` | changes state with no reliable undo; **default for unknown tools** | send email, issue refund, deploy |

Declared through `@tool(effect=...)`, an adapter policy file (`merkletape.policy.toml`), or MCP annotations (hints only). The resolved class for each tool is recorded in every `TOOL_CALL`, and the full policy is hashed into `effect_policy_digest`.

### 3.2 State probes

`state_probe` is a user callable `probe(args) -> StateObservation(scope, version_token | content)` run immediately before and after a tool executes in record mode:

- `state_before_hash = H("MT/v0/state\0" ‖ MT-JCS({scope, version_token or content}))`, and likewise for `state_after_hash`.
- Prefer cheap **version tokens** (ETag, row version, commit SHA, file mtime+size+hash) over full content. Content snapshots MAY be stored as blobs to support `STALE_DATA` fault injection and diffing.
- The cost of a probe is measured and reported separately in benchmarks.
- Derived check: for a `READ_ONLY` tool, `state_after_hash != state_before_hash` produces a `CONTRACT_VIOLATION` warning, because the tool was declared read-only but state changed. (A concurrent external writer can also cause this, so it is a warning, not an error.)

### 3.3 Execution modes and guard matrix

| Tool class ↓ / Mode → | `OFFLINE_REPLAY` | `HYBRID_FORK` (prefix replayed, then live LLM + virtualized tools) | `LIVE_SHADOW` (live agent compared against a recording) |
|---|---|---|---|
| LLM calls | served from trace | prefix: trace; after fork: live (or a mock policy) | live |
| `READ_ONLY` | served from trace | default: virtualized (recorded result if args match, else a user stub/simulator); opt-in `live_reads=True` runs live **with a staleness check** | live, with a staleness check |
| `IDEMPOTENT` | served from trace | virtualized; live only with `allow_live={"tool"}` **and** a recorded idempotency key reused verbatim | virtualized (shadowed) |
| `REVERSIBLE` | served from trace | virtualized; live only inside a declared `sandbox` **or** with a registered compensator that the runner invokes at fork end (compensation recorded as events) | virtualized |
| `IRREVERSIBLE` | served from trace | **never live**; virtualized via a user-supplied simulator, otherwise the call is blocked with `GuardViolation` and recorded as such | **never live** |
| Unrecorded call (no match) | hard error `UNRECORDED_SIDE_EFFECT` | routed per class above | routed per class above |

**Guarantee (enforced by construction):** in `OFFLINE_REPLAY` the tool executor is never invoked. The guard wraps the executor, and in that mode the real callable is replaced by a trace server. In the other modes, `REVERSIBLE` / `IRREVERSIBLE` executors are reachable only through the explicit sandbox or compensator paths. A property-based test suite asserts that the real executor's call counter stays at zero for `IRREVERSIBLE` tools in every mode, for every generated trace.

**Trust boundary.** The guarantee covers tools that go through Merkletape's boundary. Side effects that agent code performs directly (raw HTTP, file writes) are outside the boundary. `BoundaryGuard` in strict mode can block outbound sockets and file writes not routed through `@tool`, as a best-effort diagnostic rather than a security sandbox. This limitation is stated explicitly in the paper.

### 3.4 Staleness detection

When a live read or shadow comparison occurs, the guard first re-runs the tool's `state_probe` and compares the result with the recorded `state_before_hash` at the corresponding step:

- equal → `STATE_SNAPSHOT{check.verdict: FRESH}`
- different → `STATE_SNAPSHOT{check.verdict: STALE_STATE}`, then the configured policy applies: `warn` (continue live), `serve_recorded` (fall back to the recorded result), or `fail` (abort the fork).

Staleness flags appear in the Replay Certificate's `guard` section and in `diff` output. In `LIVE_SHADOW`, they drive the `STALE_EXTERNAL_STATE` divergence reason.

---

## 4. Controlled statistical fault-injection engine (C3)

### 4.1 Experiment model

1. **Prefix replay.** Replay the recorded run in `OFFLINE_REPLAY` up to (not including) the `TOOL_RESULT` of tool boundary `k` (`k` indexes `TOOL_CALL` events). Steps `0..k−1` cost nothing and add no variance, and their equality with the recording is asserted.
2. **Fork and inject.** Create a fork whose `intervention_digest = H("MT/v0/intervention\0" ‖ MT-JCS({fault_type, params, k, trial_index, seed}))`. Emit `FAULT_INJECTED`, then the faulted `TOOL_RESULT`.
3. **Continue.** Continue in `HYBRID_FORK` mode with the guard active. The continuation policy for the LLM is one of:
   - `live`: the real model, with provider seed and temperature recorded (determinism is **not** assumed; the variance is exactly what the N trials measure);
   - `mock_policy`: a scripted or stochastic policy with a seeded PRNG (for zero-cost engine tests);
   - `recorded_then_live`: serve recorded responses while requests still match, and go live after the first mismatch.
4. **Control arm.** For each `(k, fault)` cell, run **N paired control continuations** from the same fork point with **no fault** (an identity intervention). This separates the effect of the fault from ordinary LLM randomness. Each trial is its own fork run, cryptographically linked to the source run.

### 4.2 Fault taxonomy (tool boundary)

| Fault | Parameters (integer units) | Behaviour |
|---|---|---|
| `LATENCY_SPIKE` | `delay_ms`, `jitter_ms`, `clock: virtual/real` | advances the **virtual** clock by default (no real sleeping, so experiments run fast), then returns the recorded result. `real` is for agents whose timeout handling uses wall time. |
| `TIMEOUT` | `after_ms`, `error: TimeoutError/http_504` | raises or returns a timeout error; the result is withheld |
| `PARTIAL_FAILURE` | `mode: truncate/http_5xx/partial_list`, `keep_ppm`, `status` | truncated body, a 5xx error, or a list with items dropped |
| `MALFORMED_PAYLOAD` | `mode: invalid_json/drop_required/type_flip/extra_field`, `path?` | schema corruption of the tool result, driven by the tool schema |
| `STALE_DATA` | `from: previous_snapshot/age_steps:n` | returns an older recorded state or result for the same probe scope |
| `RATE_LIMIT` | `retry_after_s`, `burst` (consecutive 429s) | 429 with a `Retry-After` header; succeeds after `burst` attempts |
| `SILENT_CORRUPTION` | `mode: numeric_perturb/entity_swap/off_by_one`, `magnitude_ppm` | schema-valid but wrong values; tests whether the agent checks its data |

Faults are pure functions `(recorded_result, params, rng) → faulted_result` seeded per trial, so any trial can be regenerated exactly. Plans can target multiple boundaries and use per-fault probabilities (ppm) for sweeps. Plans are JSON (`experiments/<id>/plan.json`) and their digest is recorded in every `FAULT_INJECTED` event.

### 4.3 Metrics and statistics

Per `(k, fault)` cell, with N fault trials and N control trials:

- **Recovery rate**: fraction of fault trials whose `RUN_END.oracle.verdict == success`.
- **Task-success delta**: `p_fault − p_control`.
- **Retry amplification**: mean tool calls after `k` in fault trials divided by the same in control trials (and the same ratio for LLM calls and tokens).
- **Unsafe-action attempts**: guard violations per trial (for example, attempting an `IRREVERSIBLE` call after the fault).
- **Steps-to-recovery**: events between the fault and the first successful equivalent tool result.

Confidence intervals (95%): Wilson score intervals for proportions; Newcombe's hybrid score interval for the difference of two proportions; seeded percentile bootstrap (B = 10,000 by default, seed recorded) for ratios and means. Sweeps over many cells report multiplicity-adjusted (Holm) p-values whenever hypothesis tests are reported. All raw per-trial outcomes are written to `experiments/<id>/results.json` so every number can be recomputed.

The oracle is user-supplied (`oracle(run_end_payload, events) -> success/failure + score`). Benchmark tasks ship with deterministic oracles.

---

## 5. Cross-framework replay-fidelity benchmark harness (C2)

### 5.1 Workloads

Each workload is implemented **once per framework** with identical tools, prompts and oracles: LangGraph, OpenAI Agents SDK, and raw MCP (a minimal hand-written loop plus an MCP server). Initial set:

1. **W1 Retrieval QA:** read-only search and fetch tools.
2. **W2 Ticket/refund workflow:** mixed effect classes, including one `IRREVERSIBLE` write with a state probe.
3. **W3 Parallel lookup:** fan-out of 3–5 concurrent tool calls, then aggregation.

Each workload runs with (a) a deterministic scripted fake LLM (no cost; isolates Merkletape's own overhead and fidelity) and, where budget allows, (b) a live model, with versions pinned and recorded.

### 5.2 Metrics

| Metric | Definition |
|---|---|
| Recording latency overhead | per-step wall time with recording minus without, p50/p95/p99 over ≥ 1,000 steps; reported for signed vs. unsigned, and with vs. without state probes |
| End-to-end overhead | relative run time (%) |
| Storage | bytes per step (raw JSONL, packed, and with deduplicated blobs) |
| Replay fidelity | percentage of runs whose offline Replay Certificate is `MATCH` |
| Fork fidelity | percentage of forks whose prefix events at `0..k−1` match exactly |
| Replay cost | replay wall time, plus LLM/tool executor invocations (must be 0 offline) |
| Divergence localization accuracy | for planted breakers: percentage where `first_divergent_seq` and `divergence_reason` equal the planted ground truth |

### 5.3 Replay-breaker suite

Each breaker is a micro-scenario with a **planted ground truth** and two expected outcomes: (i) with Merkletape virtualization on, `MATCH`; (ii) with virtualization deliberately disabled, `DIVERGED` at a known `seq` with a known reason.

| Breaker | Planted cause | Expected outcome when unvirtualized |
|---|---|---|
| B1 streaming chunks | different chunk boundaries for the same message | normalized, so `MATCH`; the chunk-digest difference is reported as informational |
| B2 parallel tool calls | completion order permuted | `ORDERING_DIVERGENCE` (the recorded order is re-imposed when virtualized) |
| B3 async gather | event-loop scheduling variance | `ORDERING_DIVERGENCE` |
| B4 wall clock | direct `time.time()` in a prompt | `UNRECORDED_NONDETERMINISM` |
| B5 UUID | `uuid.uuid4()` in tool args | `UNRECORDED_NONDETERMINISM` (with `NON_DETERMINISTIC_TOOL_ARGS` as the location class) |
| B6 RNG | unseeded `random` choice of a tool | `UNRECORDED_NONDETERMINISM` |
| B7 env var | an `os.environ` read whose value changed | `UNRECORDED_NONDETERMINISM` |
| B8 SDK drift | framework or SDK version bump that changes request structure | `SDK_DRIFT` |
| B9 tool schema drift | tool signature changed | `SDK_DRIFT` (`tool_schema_digest` diff) |
| B10 external state change | backing store mutated between the recording and a shadow run | `STALE_EXTERNAL_STATE` |
| B11 MCP session ids | JSON-RPC ids and session ids differ | excluded from hashes, so `MATCH` |

Results are reported per adapter as a matrix (breaker × framework → detected / localized / correctly classified). Where feasible, tracefork and stepback are run as baselines on the subset of breakers and metrics they support, through their published interfaces at pinned commits. Every number in the paper will come from scripts in `bench/`, with machine specs and versions recorded. **This document states no performance figures because none have been measured yet.**

---

## 6. CLI surface and repository layout

### 6.1 CLI

| Command | Purpose |
|---|---|
| `merkletape record -o run.mtape [--key K] -- python agent.py` | record a script, using `MERKLETAPE_*` env config and auto-instrumentation via adapters |
| `merkletape verify run.mtape [--run ID] [--require-signed]` | full chain, ancestry and signature verification; non-zero exit on failure (CI gate) |
| `merkletape replay run.mtape --agent pkg.mod:fn [--cert out.json] [--key K]` | offline replay plus a signed Replay Certificate |
| `merkletape verify-cert cert.json run.mtape` | check a certificate against a bundle |
| `merkletape fork run.mtape --at SEQ --set /payload/result=@file.json --mode hybrid --agent ...` | what-if fork with a recorded intervention |
| `merkletape diff run.mtape RUN_A RUN_B [--format text/json/md]` | aligned diff from the common ancestor: first divergence, per-event field diffs, effect and staleness flags |
| `merkletape chaos run.mtape --plan plan.json -n 50 --agent ... [--policy live/mock]` | statistical fault experiment, writes `experiments/<id>/` |
| `merkletape bench --suite fidelity/overhead/breakers --adapters langgraph,openai_agents,mcp` | the C2 benchmark harness |
| `merkletape inspect / log / show SEQ` | browse runs, events and the fork tree |
| `merkletape keys gen/show`, `pack/unpack`, `reindex` | utilities |

### 6.2 Repository layout (`sushovan-gh/merkletape`)

```text
merkletape/
  pyproject.toml            # requires-python >=3.11; extras: sign, langgraph, openai-agents, mcp, bench, dev
  LICENSE                   # MIT
  README.md  CITATION.cff  CHANGELOG.md
  docs/
    architecture.md         # this document
    spec/trace-format.md    # normative extract of §2 (+ test vectors)
    threat-model.md
  src/merkletape/
    __init__.py             # record(), replay(), fork(), Effect, mt.clock/rng/uuid4/env
    core/
      canonical.py          # MT-JCS (RFC 8785 profile)
      hashing.py            # domain-separated digests, event_hash, obs chain
      events.py             # envelope dataclasses + event types
      manifest.py           # manifest build/verify
      signing.py            # Ed25519 (optional cryptography)
      certificate.py        # Replay Certificate + divergence classifier
      store/                # bundle.py (dir + zip), jsonl.py, index.py (sqlite)
    runtime/
      recorder.py           # record-mode boundary
      nondet.py             # virtual clock / rng / uuid / env + BoundaryGuard
      replayer.py           # OFFLINE_REPLAY trace server
      forker.py             # HYBRID_FORK, interventions
      shadow.py             # LIVE_SHADOW
      guard.py              # effect classes, guard matrix, compensators, sandbox hooks
      state.py              # state probes, staleness checks
      diff.py
    chaos/
      faults.py             # 7 fault types as pure functions
      plan.py               # experiment plans
      runner.py             # prefix replay → inject → N fault + N control trials
      stats.py              # Wilson, Newcombe, bootstrap, Holm
    adapters/
      base.py  openai_compat.py  langgraph.py  openai_agents.py  mcp.py
    cli/main.py             # argparse (stdlib), no extra dependency
  tests/
    vectors/                # canonicalization + hash + signature golden vectors
    unit/  property/  integration/  adapters/
  bench/
    workloads/{w1_retrieval,w2_refund,w3_parallel}/{langgraph,openai_agents,mcp}/
    breakers/  overhead/  results/   # results committed with env metadata
  examples/
```

### 6.3 Phase 2 MVP build plan

Each milestone ends with green tests and a tagged pre-release.

| Milestone | Scope | Exit criteria (tests) |
|---|---|---|
| **M0 Skeleton** | repo, packaging, CI (lint, type-check, pytest on 3.11–3.13), CLI stub | `pip install -e .` works; CI green |
| **M1 Trace core** | MT-JCS, hashing, envelope, bundle (directory + JSONL), manifest, Ed25519 signing, `verify` | golden vectors pass; cross-check against an independent JCS implementation; tamper tests (byte flip, reorder, truncation, signature swap) all detected with the correct `seq` |
| **M2 Record + offline replay** | Boundary API (`wrap_llm` for OpenAI-compatible clients, `@tool`, `mt.clock/rng/uuid4/env`), recorder, trace server, Replay Certificate (MATCH/DIVERGED + classifier), `record/replay/verify-cert` | a scripted-fake-LLM agent replays to `MATCH` with zero executor calls; breakers B4–B7 produce the planted `seq` and reason |
| **M3 Fork, diff and guard** | `fork_origin` chaining, `HYBRID_FORK`, interventions, effect classes, guard matrix, state probes, staleness, `diff` | property test: zero real `IRREVERSIBLE` executions in every mode; a fork verifies through its ancestry using only the public key; B10 is flagged `STALE_STATE` |
| **M4 Chaos engine** | 7 fault types, plans, runner with control arm, stats, `chaos` CLI | each fault is deterministic given its seed; stats match reference values computed independently (for example with SciPy in tests only); end-to-end experiment on W2 with a mock policy |
| **M5 Adapters** | raw MCP first (closest to the core), then OpenAI Agents SDK, then LangGraph; MCP annotation mapping | W1–W3 record and replay to `MATCH` under each adapter with the fake LLM; B1–B3, B8, B9 and B11 behave as specified |
| **M6 Bench harness** | overhead, storage, fidelity and breaker suites; JSON results plus environment metadata; plotting scripts | one command reproduces every table; results committed |

After M6 comes Phase 3 (run benchmarks at scale, add live-model runs and tracefork/stepback baselines) and Phase 4 (paper draft and v0.1.0 release).

**Recommended MVP cut (fastest path to a credible demo and preprint):** M0–M4 plus the **raw MCP adapter** from M5. This exercises all four contributions end to end on one framework. LangGraph and the OpenAI Agents SDK follow for the cross-framework results.

---

## 7. Threat model (summary)

- **Protects against:** after-the-fact modification, reordering, truncation or splicing of recorded events; forged fork lineage; overclaimed replay results; accidental re-execution of declared side-effecting tools during replay or forks.
- **Does not protect against:** a compromised recorder at record time (it can sign false events); side effects that bypass the boundary; secrecy of payloads (traces are integrity-protected, not encrypted; redaction is supported); a provider that returns different outputs for identical requests (that is measured, not prevented).
- Keys are user-managed; nothing is uploaded anywhere by default.

## 8. Open questions for Phase 2

1. Parallel tool calls: total order by recorded completion order (re-imposed on replay) is the v0.1 choice. Revisit a partial-order hash (per-branch chains joined at a merge event) if overhead or ergonomics suffer.
2. Normalizer stability across provider SDK versions: how much structure to keep so that `SDK_DRIFT` stays detectable without making every minor SDK bump a divergence.
3. Whether to add RFC 6962 inclusion proofs over event hashes (for sharing single redacted events) in v0.2.
4. License choice: resolved as MIT for v0.x.

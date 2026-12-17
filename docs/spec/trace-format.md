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

"""Regenerate tests/vectors/hash_vectors.json (golden regression vectors).

Run from the repository root:  python tests/vectors/generate_vectors.py
The formulas behind these values are also re-derived independently in tests/unit/test_hashing.py.
"""

from __future__ import annotations

import json
from pathlib import Path

from merkletape.core.events import attach_obs, make_actor, make_event
from merkletape.core.hashing import ZERO_DIGEST, canonical_header, payload_digest
from merkletape.core.manifest import build_manifest, sign_manifest
from merkletape.core.signing import from_seed

SEED = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
RUN_ID = "r_0123456789abcdef"

FIXED_ENV = {
    "python": "3.12.4",
    "platform": "linux-x86_64",
    "merkletape": "0.1.0.dev0",
    "packages": {},
    "adapter": "core",
    "adapter_version": "0.1.0.dev0",
    "tool_schemas_digest": None,
    "agent_code_digest": None,
}


def build() -> dict:
    payloads = [{}, {"b": 2, "a": [1, "x", None]}, {"text": "caf\u00e9 \U0001f600", "p": 0.5}]
    e0 = make_event(
        run_id=RUN_ID, seq=0, event_type="RUN_START", parent_event_hash=ZERO_DIGEST,
        payload={"agent": {"name": "vec", "entrypoint": "vec:agent"}, "task_input": "hi",
                 "config_digest": payload_digest({}), "adapter": "core", "mode": "RECORD"},
        actor=make_actor("runtime", "run"),
    )
    e1 = make_event(
        run_id=RUN_ID, seq=1, event_type="TOOL_CALL", parent_event_hash=e0["event_hash"],
        payload={"tool": "issue_refund", "args": {"customer_id": "C-9", "amount_cents": 500},
                 "tool_schema_digest": payload_digest({"name": "issue_refund"})},
        actor=make_actor("tool", "issue_refund", "c_0001"), side_effect_class="IRREVERSIBLE",
    )
    attach_obs(e0, ZERO_DIGEST, wall_clock_ns=1797537362000000000, monotonic_ns=1000,
               duration_ns=0)
    attach_obs(e1, e0["obs"]["obs_hash"], wall_clock_ns=1797537362000500000,
               monotonic_ns=501000, duration_ns=250)
    manifest = build_manifest(run_id=RUN_ID, events=[e0, e1], environment_fingerprint=FIXED_ENV,
                              effect_policy_digest=payload_digest({"issue_refund": "IRREVERSIBLE"}))
    signed = sign_manifest(manifest, from_seed(SEED))
    return {
        "description": "Golden Merkletape hash vectors (merkletape/0.1). Do not edit by hand.",
        "payload_digests": [{"payload": p, "digest": payload_digest(p)} for p in payloads],
        "events": [
            {"envelope": e, "canonical_header": canonical_header(e).decode()} for e in (e0, e1)
        ],
        "manifest_unsigned": manifest,
        "manifest_signed": signed,
        "signing_seed_hex": SEED.hex(),
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("hash_vectors.json")
    out.write_text(json.dumps(build(), indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {out}")

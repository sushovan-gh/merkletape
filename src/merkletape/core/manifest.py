"""Run manifest build and signing (docs/architecture.md section 2.5)."""

from __future__ import annotations

import platform
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from merkletape._version import __version__
from merkletape.core.events import SCHEMA_VERSION
from merkletape.core.hashing import manifest_signing_input
from merkletape.core.signing import SigningKey

CANONICALIZATION = "MT-JCS/RFC8785"
HASH_ALG = "sha256"

MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "run_id",
        "fork_origin",
        "event_count",
        "head_seq",
        "root_hash",
        "obs_root_hash",
        "first_event_hash",
        "ancestors",
        "canonicalization",
        "hash_alg",
        "normalizers",
        "environment_fingerprint",
        "effect_policy_digest",
        "key_id",
        "public_key",
        "signature",
    }
)


def environment_fingerprint(
    *,
    packages: Mapping[str, str] | None = None,
    adapter: str = "core",
    adapter_version: str = __version__,
    tool_schemas_digest: str | None = None,
    agent_code_digest: str | None = None,
) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": f"{sys.platform}-{platform.machine().lower()}",
        "merkletape": __version__,
        "packages": dict(sorted((packages or {}).items())),
        "adapter": adapter,
        "adapter_version": adapter_version,
        "tool_schemas_digest": tool_schemas_digest,
        "agent_code_digest": agent_code_digest,
    }


def build_manifest(
    *,
    run_id: str,
    events: Sequence[Mapping[str, Any]],
    environment_fingerprint: Mapping[str, Any],
    effect_policy_digest: str,
    normalizers: Mapping[str, Any] | None = None,
    ancestors: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build an unsigned manifest ("signature": null) committing to both chain heads."""
    if not events:
        raise ValueError("cannot build a manifest for an empty run")
    first, last = events[0], events[-1]
    return {
        "schema_version": first["schema_version"],
        "run_id": run_id,
        "fork_origin": first["fork_origin"],
        "event_count": len(events),
        "head_seq": last["seq"],
        "root_hash": last["event_hash"],
        "obs_root_hash": last["obs"]["obs_hash"],
        "first_event_hash": first["event_hash"],
        "ancestors": [dict(a) for a in ancestors],
        "canonicalization": CANONICALIZATION,
        "hash_alg": HASH_ALG,
        "normalizers": dict(normalizers or {}),
        "environment_fingerprint": dict(environment_fingerprint),
        "effect_policy_digest": effect_policy_digest,
        "key_id": None,
        "public_key": None,
        "signature": None,
    }


def sign_manifest(manifest: Mapping[str, Any], key: SigningKey) -> dict[str, Any]:
    signed = dict(manifest)
    signed["key_id"] = key.key_id
    signed["public_key"] = key.public_key_b64
    signed["signature"] = None
    signed["signature"] = key.sign(manifest_signing_input(signed))
    return signed


__all__ = [
    "CANONICALIZATION",
    "HASH_ALG",
    "MANIFEST_FIELDS",
    "SCHEMA_VERSION",
    "build_manifest",
    "environment_fingerprint",
    "sign_manifest",
]

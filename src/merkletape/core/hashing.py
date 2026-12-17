"""Domain-separated SHA-256 digests (docs/architecture.md sections 2.1-2.6).

Digests are written as "sha256:<64 lowercase hex>". In the concatenations of the spec,
H(x) for a digest string x means its raw 32-byte value.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any

from merkletape.core.canonical import canonicalize

TAG_PAYLOAD = b"MT/v0/payload\x00"
TAG_EVENT = b"MT/v0/event\x00"
TAG_OBS = b"MT/v0/obs\x00"
TAG_MANIFEST = b"MT/v0/manifest\x00"
TAG_CERT = b"MT/v0/cert\x00"
TAG_INTERVENTION = b"MT/v0/intervention\x00"
TAG_STATE = b"MT/v0/state\x00"

ZERO_DIGEST = "sha256:" + "0" * 64
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

#: Envelope fields excluded from canonical_header.
HEADER_EXCLUDED = frozenset({"payload", "payload_digest", "parent_event_hash", "event_hash", "obs"})


class DigestFormatError(ValueError):
    """Raised for a malformed sha256:<hex> digest string."""


def format_digest(raw: bytes) -> str:
    return "sha256:" + raw.hex()


def is_digest(value: object) -> bool:
    return isinstance(value, str) and _DIGEST_RE.match(value) is not None


def digest_bytes(digest: str) -> bytes:
    """Return the raw 32 bytes of a sha256:<hex> digest string (H(x) in the spec)."""
    if not is_digest(digest):
        raise DigestFormatError(f"not a sha256 digest: {digest!r}")
    return bytes.fromhex(digest[7:])


def tagged_digest(tag: bytes, *parts: bytes) -> str:
    h = hashlib.sha256(tag)
    for part in parts:
        h.update(part)
    return format_digest(h.digest())


def payload_digest(payload: Any) -> str:
    """H("MT/v0/payload\\0" || MT-JCS(payload))."""
    return tagged_digest(TAG_PAYLOAD, canonicalize(payload))


def canonical_header(envelope: Mapping[str, Any]) -> bytes:
    """MT-JCS of the envelope minus payload, links, output hash and observations. No floats."""
    header = {k: v for k, v in envelope.items() if k not in HEADER_EXCLUDED}
    return canonicalize(header, allow_floats=False)


def event_hash(envelope: Mapping[str, Any]) -> str:
    """SHA256("MT/v0/event\\0" || header || H(parent_event_hash) || H(payload_digest))."""
    return tagged_digest(
        TAG_EVENT,
        canonical_header(envelope),
        digest_bytes(envelope["parent_event_hash"]),
        digest_bytes(envelope["payload_digest"]),
    )


def obs_hash(event_hash_value: str, obs: Mapping[str, Any], prev_obs_hash: str) -> str:
    """SHA256("MT/v0/obs\\0" || H(event_hash) || MT-JCS(obs minus obs_hash) || H(prev))."""
    body = {k: v for k, v in obs.items() if k != "obs_hash"}
    return tagged_digest(
        TAG_OBS,
        digest_bytes(event_hash_value),
        canonicalize(body, allow_floats=False),
        digest_bytes(prev_obs_hash),
    )


def state_digest(scope: str, *, version_token: Any = None, content: Any = None) -> str:
    """H("MT/v0/state\\0" || MT-JCS({scope, version_token or content}))."""
    body: dict[str, Any] = {"scope": scope}
    if version_token is not None:
        body["version_token"] = version_token
    else:
        body["content"] = content
    return tagged_digest(TAG_STATE, canonicalize(body))


def intervention_digest(intervention: Any) -> str:
    return tagged_digest(TAG_INTERVENTION, canonicalize(intervention))


def manifest_signing_input(manifest: Mapping[str, Any]) -> bytes:
    """"MT/v0/manifest\\0" || MT-JCS(manifest minus signature)."""
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return TAG_MANIFEST + canonicalize(body, allow_floats=False)


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    """Digest of the complete manifest (signature included), used to reference it."""
    return tagged_digest(TAG_MANIFEST, canonicalize(dict(manifest), allow_floats=False))


def cert_signing_input(cert: Mapping[str, Any]) -> bytes:
    """"MT/v0/cert\\0" || MT-JCS(cert minus signature)."""
    body = {k: v for k, v in cert.items() if k != "signature"}
    return TAG_CERT + canonicalize(body, allow_floats=False)


def cert_digest(cert: Mapping[str, Any]) -> str:
    return tagged_digest(TAG_CERT, canonicalize(dict(cert), allow_floats=False))

"""Optional Ed25519 signing via the cryptography package (merkletape[signing]).

Without the package, nothing is signed: manifests and certificates carry "signature": null
and verification reports them as unsigned. A present signature that cannot be checked is never
treated as valid.
"""

from __future__ import annotations

import base64
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )

    HAVE_CRYPTO = True
except ImportError:  # pragma: no cover - exercised in the no-extra CI job
    HAVE_CRYPTO = False

DEFAULT_KEY_PATH = Path("~/.merkletape/id_ed25519")


class SigningUnavailableError(RuntimeError):
    """Raised when signing or signature checks need the optional cryptography package."""


def _require_crypto() -> None:
    if not HAVE_CRYPTO:
        raise SigningUnavailableError(
            "Ed25519 needs the optional extra: pip install 'merkletape[signing]'"
        )


def b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64u_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def key_id_for(public_raw: bytes) -> str:
    """ed25519:<first 16 hex of SHA256(raw public key)>."""
    return "ed25519:" + hashlib.sha256(public_raw).hexdigest()[:16]


@dataclass(frozen=True)
class SigningKey:
    """An Ed25519 private key held by the user."""

    _private: Any

    @property
    def public_raw(self) -> bytes:
        pub = self._private.public_key()
        raw: bytes = pub.public_bytes(
            encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
        )
        return raw

    @property
    def public_key_b64(self) -> str:
        return b64u_encode(self.public_raw)

    @property
    def key_id(self) -> str:
        return key_id_for(self.public_raw)

    def sign(self, message: bytes) -> str:
        sig: bytes = self._private.sign(message)
        return b64u_encode(sig)


def generate() -> SigningKey:
    _require_crypto()
    return SigningKey(Ed25519PrivateKey.generate())


def from_seed(seed: bytes) -> SigningKey:
    """Deterministic key from a 32-byte seed (RFC 8032 private key); used for test vectors."""
    _require_crypto()
    return SigningKey(Ed25519PrivateKey.from_private_bytes(seed))


def save(key: SigningKey, path: str | Path, *, overwrite: bool = False) -> tuple[Path, Path]:
    """Write the private key (PKCS#8 PEM, mode 0600) and <path>.pub (base64url raw key)."""
    _require_crypto()
    priv_path = Path(path).expanduser()
    pub_path = priv_path.with_name(priv_path.name + ".pub")
    if not overwrite and (priv_path.exists() or pub_path.exists()):
        raise FileExistsError(f"refusing to overwrite existing key at {priv_path}")
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    pem: bytes = key._private.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    fd = os.open(priv_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(pem)
    pub_path.write_text(key.public_key_b64 + "\n", encoding="ascii")
    return priv_path, pub_path


def load(path: str | Path) -> SigningKey:
    """Load a private key written by save() (or any unencrypted PKCS#8 Ed25519 PEM)."""
    _require_crypto()
    data = Path(path).expanduser().read_bytes()
    key = serialization.load_pem_private_key(data, password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError(f"{path} is not an Ed25519 private key")
    return SigningKey(key)


def load_public(path: str | Path) -> str:
    """Return the base64url raw public key from a .pub file or a private key file."""
    p = Path(path).expanduser()
    data = p.read_bytes()
    if data.startswith(b"-----BEGIN"):
        return load(p).public_key_b64
    text = data.decode("ascii").strip()
    if len(b64u_decode(text)) != 32:
        raise ValueError(f"{path} does not contain a 32-byte Ed25519 public key")
    return text


def verify_signature(public_key_b64: str, message: bytes, signature_b64: str) -> bool:
    """Check an Ed25519 signature. Raises SigningUnavailableError without the extra."""
    _require_crypto()
    try:
        pub = Ed25519PublicKey.from_public_bytes(b64u_decode(public_key_b64))
        pub.verify(b64u_decode(signature_b64), message)
    except (InvalidSignature, ValueError):
        return False
    return True

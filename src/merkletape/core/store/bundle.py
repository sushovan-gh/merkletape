"""The .mtape bundle: canonical directory form and reproducible single-file ZIP form.

Directory layout (docs/architecture.md section 2.7)::

    run.mtape/
      MTAPE                          magic + spec version, one line
      runs/<run_id>/events.jsonl     append-only MT-JCS envelopes
      runs/<run_id>/manifest.json
      blobs/sha256/ab/cdef...        content-addressed blobs
      certs/<cert_digest>.json
      index.sqlite                   derived, not authoritative (excluded from packs)
"""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from merkletape.core.canonical import canonicalize, loads
from merkletape.core.events import SCHEMA_VERSION

MAGIC = f"MTAPE {SCHEMA_VERSION}\n".encode("ascii")
MAGIC_PREFIX = b"MTAPE merkletape/"
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)
DERIVED_FILES = frozenset({"index.sqlite"})


class BundleError(Exception):
    """Raised for a missing, malformed or read-only bundle."""


def _check_rel(rel: str) -> str:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or not rel or "\\" in rel:
        raise BundleError(f"unsafe bundle path: {rel!r}")
    return str(p)


def json_bytes(obj: Any) -> bytes:
    """Canonical JSON with a trailing newline (manifests, certificates)."""
    return canonicalize(obj) + b"\n"


class Bundle:
    """Read access common to both bundle forms."""

    path: Path
    writable = False

    def read_bytes(self, rel: str) -> bytes | None:
        raise NotImplementedError

    def list_files(self) -> list[str]:
        raise NotImplementedError

    def run_ids(self) -> list[str]:
        ids = set()
        for rel in self.list_files():
            parts = rel.split("/")
            if len(parts) == 3 and parts[0] == "runs" and parts[2] in ("events.jsonl",):
                ids.add(parts[1])
        return sorted(ids)

    def events_bytes(self, run_id: str) -> bytes | None:
        return self.read_bytes(f"runs/{run_id}/events.jsonl")

    def manifest(self, run_id: str) -> dict[str, Any] | None:
        data = self.read_bytes(f"runs/{run_id}/manifest.json")
        if data is None:
            return None
        obj = loads(data)
        if not isinstance(obj, dict):
            raise BundleError("manifest is not a JSON object")
        return obj

    def certificates(self) -> list[tuple[str, dict[str, Any]]]:
        out = []
        for rel in self.list_files():
            if rel.startswith("certs/") and rel.endswith(".json"):
                data = self.read_bytes(rel)
                if data is not None:
                    out.append((rel, loads(data)))
        return out

    def read_blob(self, digest: str) -> bytes | None:
        hexd = digest.removeprefix("sha256:")
        return self.read_bytes(f"blobs/sha256/{hexd[:2]}/{hexd[2:]}")


class DirBundle(Bundle):
    writable = True

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _abs(self, rel: str) -> Path:
        return self.path / _check_rel(rel)

    def read_bytes(self, rel: str) -> bytes | None:
        p = self._abs(rel)
        return p.read_bytes() if p.is_file() else None

    def list_files(self) -> list[str]:
        out = []
        for root, _dirs, files in os.walk(self.path):
            for name in files:
                rel = Path(root, name).relative_to(self.path).as_posix()
                out.append(rel)
        return sorted(out)

    def write_bytes(self, rel: str, data: bytes) -> Path:
        """Atomic write (temporary file + rename)."""
        p = self._abs(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
        return p

    def events_path(self, run_id: str) -> Path:
        return self._abs(f"runs/{run_id}/events.jsonl")

    def write_manifest(self, run_id: str, manifest: dict[str, Any]) -> Path:
        return self.write_bytes(f"runs/{run_id}/manifest.json", json_bytes(manifest))

    def put_blob(self, data: bytes) -> str:
        hexd = hashlib.sha256(data).hexdigest()
        rel = f"blobs/sha256/{hexd[:2]}/{hexd[2:]}"
        if self.read_bytes(rel) is None:
            self.write_bytes(rel, data)
        return "sha256:" + hexd


class ZipBundle(Bundle):
    """Read-only view of a packed bundle."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with zipfile.ZipFile(self.path) as zf:
            self._files = {
                _check_rel(info.filename): zf.read(info)
                for info in zf.infolist()
                if not info.is_dir()
            }

    def read_bytes(self, rel: str) -> bytes | None:
        return self._files.get(_check_rel(rel))

    def list_files(self) -> list[str]:
        return sorted(self._files)


def _check_magic(data: bytes | None, where: Path) -> None:
    if data is None or not data.startswith(MAGIC_PREFIX):
        raise BundleError(f"{where} is not a Merkletape bundle (missing MTAPE magic)")


def open_bundle(path: str | Path) -> Bundle:
    p = Path(path)
    bundle: Bundle
    if p.is_dir():
        bundle = DirBundle(p)
    elif p.is_file() and zipfile.is_zipfile(p):
        bundle = ZipBundle(p)
    else:
        raise BundleError(f"no bundle at {p}")
    _check_magic(bundle.read_bytes("MTAPE"), p)
    return bundle


def create_bundle(path: str | Path) -> DirBundle:
    """Create (or reopen) a directory bundle."""
    p = Path(path)
    if p.exists():
        if not p.is_dir():
            raise BundleError(f"{p} exists and is not a directory bundle")
        if (p / "MTAPE").is_file():
            _check_magic((p / "MTAPE").read_bytes(), p)
            return DirBundle(p)
        if any(p.iterdir()):
            raise BundleError(f"{p} is a non-empty directory without MTAPE magic")
    for sub in ("runs", "blobs", "certs"):
        (p / sub).mkdir(parents=True, exist_ok=True)
    bundle = DirBundle(p)
    bundle.write_bytes("MTAPE", MAGIC)
    return bundle


def pack(src: str | Path, out: str | Path) -> Path:
    """Pack a directory bundle into a reproducible ZIP (sorted members, fixed timestamps)."""
    bundle = open_bundle(src)
    if not isinstance(bundle, DirBundle):
        raise BundleError("pack expects a directory bundle")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for rel in bundle.list_files():
            if rel in DERIVED_FILES or rel.endswith(".tmp"):
                continue
            data = bundle.read_bytes(rel)
            assert data is not None
            info = zipfile.ZipInfo(rel, date_time=ZIP_EPOCH)
            info.compress_type = (
                zipfile.ZIP_DEFLATED if rel.startswith("blobs/") else zipfile.ZIP_STORED
            )
            info.create_system = 3
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf.getvalue())
    return out_path


def unpack(src: str | Path, out_dir: str | Path) -> Path:
    """Unpack a ZIP bundle into a new directory bundle."""
    bundle = open_bundle(src)
    if not isinstance(bundle, ZipBundle):
        raise BundleError("unpack expects a packed (.zip) bundle")
    dest = Path(out_dir)
    if dest.exists() and any(dest.iterdir()):
        raise BundleError(f"{dest} already exists and is not empty")
    target = DirBundle(dest)
    for rel in bundle.list_files():
        data = bundle.read_bytes(rel)
        assert data is not None
        target.write_bytes(rel, data)
    return dest

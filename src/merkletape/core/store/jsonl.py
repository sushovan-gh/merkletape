"""Append-only JSONL of MT-JCS envelopes, one per line."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from merkletape.core.canonical import canonicalize


def encode_line(envelope: Any) -> bytes:
    return canonicalize(envelope) + b"\n"


@dataclass(frozen=True)
class SplitLines:
    """Complete lines (without newline) plus a torn final fragment, if any."""

    lines: list[bytes]
    torn: bytes | None


def split_lines(data: bytes) -> SplitLines:
    if not data:
        return SplitLines([], None)
    parts = data.split(b"\n")
    tail = parts.pop()
    return SplitLines(parts, tail if tail else None)


class JsonlAppender:
    """Appends canonical lines, flushing each one; fsync on checkpoint and close."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "ab")  # noqa: SIM115 - closed in close()

    def append(self, envelope: Any) -> int:
        line = encode_line(envelope)
        self._fh.write(line)
        self._fh.flush()
        return len(line)

    def checkpoint(self) -> None:
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        if not self._fh.closed:
            self.checkpoint()
            self._fh.close()

    def __enter__(self) -> JsonlAppender:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

"""Virtualized nondeterminism sources (mt.clock, mt.rng, mt.uuid4, mt.env) and BoundaryGuard.

Inside a recording or replay session these calls go through the session: values are recorded
as CLOCK_READ / RNG_SAMPLE events and served back exactly during replay. Outside a session they
fall back to the real sources.

BoundaryGuard is opt-in. It patches time.time, time.time_ns, uuid.uuid4, os.environ.get and the
module-level functions of the random module so that direct use by agent code is either recorded
as a detection (lenient) or rejected (strict). It is a best-effort diagnostic, not a sandbox.
"""

from __future__ import annotations

import os
import random
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from types import TracebackType
from typing import TYPE_CHECKING, Any, TypeVar

from merkletape.core import _clock
from merkletape.core.certificate import GuardDetection

if TYPE_CHECKING:
    from merkletape.runtime.session import Session

T = TypeVar("T")

_ACTIVE_SESSION: ContextVar[Session | None] = ContextVar("merkletape_session", default=None)
_ACTIVE_GUARD: ContextVar[BoundaryGuard | None] = ContextVar("merkletape_guard", default=None)

_real_random = random.Random(int.from_bytes(os.urandom(16), "big"))
_environ_get = type(os.environ).get


def active_session() -> Session | None:
    return _ACTIVE_SESSION.get()


def real_env(name: str) -> str | None:
    value: str | None = _environ_get(os.environ, name)
    return value


def real_uuid4() -> uuid.UUID:
    return uuid.UUID(bytes=os.urandom(16), version=4)


class _Clock:
    def now_ns(self) -> int:
        """Wall-clock time in ns (recorded as CLOCK_READ {source: wall})."""
        s = active_session()
        return s.clock_ns("wall") if s else _clock.wall_ns()

    def monotonic_ns(self) -> int:
        s = active_session()
        return s.clock_ns("monotonic") if s else _clock.monotonic_ns()

    def time(self) -> float:
        return self.now_ns() / 1e9


class _Rng:
    def random(self) -> float:
        s = active_session()
        return s.rng_random() if s else _real_random.random()

    def randint(self, a: int, b: int) -> int:
        s = active_session()
        return s.rng_randint(a, b) if s else _real_random.randint(a, b)

    def choice(self, seq: Sequence[T]) -> T:
        s = active_session()
        idx = s.rng_index(len(seq)) if s else _real_random.randrange(len(seq))
        return seq[idx]

    def randbytes(self, n: int) -> bytes:
        s = active_session()
        return s.rng_randbytes(n) if s else os.urandom(n)


clock = _Clock()
rng = _Rng()


def uuid4() -> uuid.UUID:
    """A UUID4 recorded as RNG_SAMPLE {kind: uuid4}."""
    s = active_session()
    return s.rng_uuid4() if s else real_uuid4()


def env(name: str, default: str | None = None) -> str | None:
    """An environment variable read recorded as RNG_SAMPLE {kind: env}."""
    s = active_session()
    value = s.env_read(name) if s else real_env(name)
    return default if value is None else value


class UnrecordedNondeterminismError(RuntimeError):
    """Raised by a strict BoundaryGuard when agent code reads time/RNG/env directly."""


_RANDOM_FUNCS = (
    "random",
    "randint",
    "randrange",
    "choice",
    "choices",
    "shuffle",
    "sample",
    "uniform",
    "getrandbits",
    "randbytes",
)


#: Callers from these packages are framework or library internals (request ids, trace ids,
#: retry jitter, scheduling). Their reads are not attributed to agent code; anything they feed
#: into recorded payloads still shows up as a hash difference.
LIBRARY_PREFIXES: tuple[str, ...] = (
    "agents", "anyio", "asyncio", "concurrent", "email", "http", "httpcore", "httpx",
    "importlib", "json", "langchain", "langchain_core", "langgraph", "langsmith", "logging",
    "mcp", "openai", "opentelemetry", "pydantic", "pydantic_core", "random", "sse_starlette",
    "starlette", "tempfile", "tenacity", "threading", "typing_extensions", "uuid", "uuid_utils",
    "uvicorn", "websockets",
)


_WRAPPER_MODULES = frozenset({"os", "random", "uuid", "functools", "_collections_abc"})


def _is_library(module: str | None, prefixes: Sequence[str]) -> bool:
    if not module:
        return False
    return any(module == p or module.startswith(p + ".") for p in prefixes)


class BoundaryGuard:
    """Detect (lenient) or block (strict) nondeterminism that bypasses mt.* sources.

    Only reads made directly by agent code count: a read whose immediate caller belongs to one
    of library_prefixes (framework internals) is passed through without a detection.
    """

    def __init__(
        self, mode: str = "lenient", *, library_prefixes: Sequence[str] = LIBRARY_PREFIXES
    ) -> None:
        if mode not in ("lenient", "strict"):
            raise ValueError("BoundaryGuard mode must be 'lenient' or 'strict'")
        self.mode = mode
        self.library_prefixes = tuple(library_prefixes)
        self.detections: list[GuardDetection] = []
        self._saved: list[tuple[Any, str, Any, bool]] = []

    def _hit(self, source: str) -> None:
        s = active_session()
        self.detections.append(GuardDetection(s.next_seq if s else -1, source))
        if self.mode == "strict":
            raise UnrecordedNondeterminismError(
                f"direct {source} call bypasses the recorded boundary; use merkletape's "
                "clock/rng/uuid4/env instead"
            )

    def _wrap(self, source: str, original: Callable[..., Any]) -> Callable[..., Any]:
        def patched(*args: Any, **kwargs: Any) -> Any:
            frame: Any = sys._getframe(1)
            # Skip stdlib wrappers (os.getenv -> environ.get) to find the real caller.
            while frame is not None and frame.f_globals.get("__name__") in _WRAPPER_MODULES:
                frame = frame.f_back
            caller = frame.f_globals.get("__name__") if frame is not None else None
            if not _is_library(caller, self.library_prefixes):
                self._hit(source)
            return original(*args, **kwargs)

        return patched

    def _patch(self, owner: Any, attr: str, source: str) -> None:
        had_instance_attr = attr in getattr(owner, "__dict__", {})
        original = getattr(owner, attr)
        self._saved.append((owner, attr, original, had_instance_attr))
        setattr(owner, attr, self._wrap(source, original))

    def __enter__(self) -> BoundaryGuard:
        if _ACTIVE_GUARD.get() is not None:
            raise RuntimeError("BoundaryGuard is already active")
        self._token = _ACTIVE_GUARD.set(self)
        self._patch(time, "time", "time.time")
        self._patch(time, "time_ns", "time.time_ns")
        self._patch(uuid, "uuid4", "uuid.uuid4")
        self._patch(os.environ, "get", "os.environ.get")
        for name in _RANDOM_FUNCS:
            self._patch(random, name, f"random.{name}")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        for owner, attr, original, had_instance_attr in reversed(self._saved):
            if owner is os.environ and not had_instance_attr:
                delattr(owner, attr)
            else:
                setattr(owner, attr, original)
        self._saved.clear()
        _ACTIVE_GUARD.reset(self._token)

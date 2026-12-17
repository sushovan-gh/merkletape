"""External-state probes and staleness detection (docs/architecture.md 3.2 and 3.4)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from merkletape.core.hashing import state_digest


@dataclass(frozen=True)
class StateObservation:
    """What a state probe saw: a scope plus a cheap version token (preferred) or content."""

    scope: str
    version_token: Any = None
    content: Any = None

    @property
    def digest(self) -> str:
        return state_digest(self.scope, version_token=self.version_token, content=self.content)

    def to_payload(self, probe_name: str) -> dict[str, Any]:
        out: dict[str, Any] = {"probe": probe_name, "scope": self.scope, "digest": self.digest}
        if self.version_token is not None:
            out["version_token"] = self.version_token
        return out


class StateVerdict(StrEnum):
    FRESH = "FRESH"
    STALE_STATE = "STALE_STATE"


class StaleStateError(BaseException):
    """Raised under stale_policy="fail": aborts the run (BaseException, so agent code cannot
    swallow it with a plain 'except Exception')."""


def staleness_check(
    live: Mapping[str, Any], recorded: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """STATE_SNAPSHOT payload comparing a live probe with the recorded state_before.

    Returns None when there is no recorded observation to compare against.
    """
    if recorded is None or "digest" not in recorded:
        return None
    fresh = live["digest"] == recorded["digest"]
    verdict = StateVerdict.FRESH if fresh else StateVerdict.STALE_STATE
    out = dict(live)
    out["check"] = {"expected_digest": recorded["digest"], "verdict": verdict.value}
    return out


def is_stale(snapshot: Mapping[str, Any]) -> bool:
    check = snapshot.get("check")
    return isinstance(check, Mapping) and check.get("verdict") == StateVerdict.STALE_STATE.value

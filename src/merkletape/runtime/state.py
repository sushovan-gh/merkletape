"""External-state probes (section 3.2)."""

from __future__ import annotations

from dataclasses import dataclass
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

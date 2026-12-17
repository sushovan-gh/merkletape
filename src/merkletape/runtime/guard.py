"""Effect classes for the side-effect safety contract (section 3).

In OFFLINE_REPLAY the real tool executor is never invoked: tool results are served from the
trace. The HYBRID_FORK / LIVE_SHADOW guard matrix arrives with milestone M3.
"""

from __future__ import annotations

from merkletape.core.events import Effect

DEFAULT_EFFECT = Effect.IRREVERSIBLE


class GuardViolation(RuntimeError):
    """Raised when a call would break the side-effect safety contract."""


__all__ = ["DEFAULT_EFFECT", "Effect", "GuardViolation"]

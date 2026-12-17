"""Experiment plans (docs/architecture.md 4.1, 4.2).

A plan names the tool boundaries k to target (k indexes TOOL_CALL events of the source run, or
"all"), the faults to inject, the number of paired trials N and the master seed. Its canonical
JSON is stored as experiments/<id>/plan.json and its digest goes into every FAULT_INJECTED.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from merkletape.chaos.faults import FAULT_TYPES, FaultSpec
from merkletape.core.hashing import payload_digest

PLAN_VERSION = "merkletape-plan/0.1"


@dataclass(frozen=True)
class Plan:
    faults: tuple[FaultSpec, ...]
    targets: str | tuple[int, ...] = "all"
    trials: int = 20
    seed: int = 0
    llm_policy: str = "recorded_then_live"
    bootstrap_resamples: int = 10_000
    name: str = "experiment"
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.faults:
            raise ValueError("a plan needs at least one fault")
        if self.trials < 1:
            raise ValueError("trials must be >= 1")
        if self.targets != "all" and (
            isinstance(self.targets, str) or any(int(k) < 0 for k in self.targets)
        ):
            raise ValueError('targets must be "all" or a list of non-negative boundary indexes')
        if not 0 <= self.seed <= 2**53 - 1:
            raise ValueError("seed must be within 0..2^53-1")

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "plan_version": PLAN_VERSION,
            "name": self.name,
            "targets": self.targets if self.targets == "all" else list(self.targets),
            "faults": [f.to_json() for f in self.faults],
            "trials": self.trials,
            "seed": self.seed,
            "llm_policy": self.llm_policy,
            "bootstrap_resamples": self.bootstrap_resamples,
        }
        if self.extra:
            out["extra"] = dict(self.extra)
        return out

    @property
    def digest(self) -> str:
        return payload_digest(self.to_json())

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Plan:
        version = data.get("plan_version", PLAN_VERSION)
        if version != PLAN_VERSION:
            raise ValueError(f"unsupported plan_version {version!r}")
        targets = data.get("targets", "all")
        return cls(
            faults=tuple(FaultSpec(f["fault_type"], f.get("params") or {}) for f in data["faults"]),
            targets="all" if targets == "all" else tuple(int(k) for k in targets),
            trials=int(data.get("trials", 20)),
            seed=int(data.get("seed", 0)),
            llm_policy=str(data.get("llm_policy", "recorded_then_live")),
            bootstrap_resamples=int(data.get("bootstrap_resamples", 10_000)),
            name=str(data.get("name", "experiment")),
            extra=dict(data.get("extra") or {}),
        )

    @classmethod
    def sweep(
        cls,
        fault_types: Sequence[str] = FAULT_TYPES,
        *,
        targets: str | Sequence[int] = "all",
        **kw: Any,
    ) -> Plan:
        """All listed fault types with default parameters over the given boundaries."""
        t: str | tuple[int, ...] = "all" if targets == "all" else tuple(int(k) for k in targets)
        return cls(faults=tuple(FaultSpec(ft) for ft in fault_types), targets=t, **kw)


def trial_seed(plan_seed: int, k: int, fault_index: int, trial_index: int) -> int:
    """Per-trial seed (48-bit, so it hashes as a plain JSON integer). Shared by both arms."""
    h = hashlib.sha256(f"merkletape-trial:{plan_seed}:{k}:{fault_index}:{trial_index}".encode())
    return int.from_bytes(h.digest()[:6], "big")

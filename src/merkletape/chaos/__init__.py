"""Fault injection at the tool boundary. M3 ships the pure fault library used by fork
interventions; the paired experiment runner arrives with M4."""

from merkletape.chaos.faults import (
    DEFAULT_PARAMS,
    FAULT_TYPES,
    FaultContext,
    FaultNotApplicable,
    FaultOutcome,
    FaultSpec,
    apply_fault,
)

__all__ = [
    "DEFAULT_PARAMS",
    "FAULT_TYPES",
    "FaultContext",
    "FaultNotApplicable",
    "FaultOutcome",
    "FaultSpec",
    "apply_fault",
]

"""Controlled, statistically paired fault injection at the tool boundary (milestone M4)."""

from merkletape.chaos.faults import (
    DEFAULT_PARAMS,
    FAULT_TYPES,
    FaultContext,
    FaultNotApplicable,
    FaultOutcome,
    FaultSpec,
    apply_fault,
)
from merkletape.chaos.plan import PLAN_VERSION, Plan, trial_seed
from merkletape.chaos.runner import (
    Boundary,
    ExperimentReport,
    TrialOutcome,
    run_experiment,
    status_oracle,
    tool_boundaries,
)
from merkletape.chaos.stats import Interval, holm, newcombe_diff, paired_ratio_bootstrap, wilson

__all__ = [
    "DEFAULT_PARAMS",
    "FAULT_TYPES",
    "PLAN_VERSION",
    "Boundary",
    "ExperimentReport",
    "FaultContext",
    "FaultNotApplicable",
    "FaultOutcome",
    "FaultSpec",
    "Interval",
    "Plan",
    "TrialOutcome",
    "apply_fault",
    "holm",
    "newcombe_diff",
    "paired_ratio_bootstrap",
    "run_experiment",
    "status_oracle",
    "tool_boundaries",
    "trial_seed",
    "wilson",
]

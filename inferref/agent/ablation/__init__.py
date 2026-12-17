"""Controlled evaluation ablation arms, ordering and statistics (v0.3)."""

from inferref.agent.ablation.arms import (
    ARMS,
    NO_INFERREF_ARM,
    arm_diagnostic_mode,
    no_inferref_prompt,
    resolve_arms,
    validate_repeat_options,
)
from inferref.agent.ablation.ordering import (
    TrialDescriptor,
    build_trial_order,
    randomization_seed,
)
from inferref.agent.ablation.statistics import aggregate_trials, percentile_stats

__all__ = [
    "ARMS",
    "NO_INFERREF_ARM",
    "TrialDescriptor",
    "aggregate_trials",
    "arm_diagnostic_mode",
    "build_trial_order",
    "no_inferref_prompt",
    "percentile_stats",
    "randomization_seed",
    "resolve_arms",
    "validate_repeat_options",
]

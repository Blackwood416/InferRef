"""Deterministic repeat/randomization ordering for evaluation v0.3."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TrialDescriptor:
    agent: str
    arm: str
    trial_index: int
    randomized_position: int


def randomization_seed(
    benchmark_id: str,
    agents: Sequence[str],
    arms: Sequence[str],
    repeats: int,
) -> int:
    material = f"{benchmark_id}:{','.join(agents)}:{','.join(arms)}:{repeats}"
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def build_trial_order(
    *,
    benchmark_id: str,
    agents: Sequence[str],
    arms: Sequence[str],
    repeats: int,
    randomize_order: bool,
) -> tuple[tuple[TrialDescriptor, ...], int | None]:
    base = [
        (agent, arm, trial_index)
        for agent in agents
        for arm in arms
        for trial_index in range(repeats)
    ]
    seed = (
        randomization_seed(benchmark_id, agents, arms, repeats)
        if randomize_order
        else None
    )
    if seed is not None:
        random.Random(seed).shuffle(base)
    descriptors = tuple(
        TrialDescriptor(
            agent=agent,
            arm=arm,
            trial_index=trial_index,
            randomized_position=position,
        )
        for position, (agent, arm, trial_index) in enumerate(base)
    )
    return descriptors, seed

"""Causal imitation learning (taxonomy Task 6).

Imitate an expert from demonstrations when unobserved confounders drive both the expert's actions
and the outcome. A naive behavioral-cloning learner that clones the *marginal* action distribution
is biased: it acts independently of the confounding the expert used, so its value is the
interventional ``sum_a P(a) E[Y|do(a)]``, not the observational ``E[Y]``. A causal imitator that
clones ``P(A | Z)`` for a back-door-admissible *observed* set ``Z`` reproduces the expert's reward
when imitation is feasible. ``is_imitable`` decides feasibility and returns ``None`` (rather than a
biased policy) when no observed admissible set exists.

Faithful to J. Zhang, D. Kumor, E. Bareinboim, *Causal Imitation Learning with Unobserved
Confounders*, NeurIPS 2020. No external code is ported.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from causalrl._codes import integer_codes
from causalrl.agents.base import BatchAgent

__all__ = ["BehavioralCloning", "CausalImitator"]


class BehavioralCloning(BatchAgent):
    """Naive imitator: clones the marginal action distribution ``P(A)``, ignoring covariates."""

    def __init__(self, n_actions: int, seed: int | None = None) -> None:
        self.n_actions = n_actions
        self._rng = np.random.default_rng(seed)
        self._probs = np.ones(n_actions) / n_actions

    def fit(self, demonstrations: Mapping[str, np.ndarray], *, action: str) -> BehavioralCloning:
        """Clone the demonstrated action frequencies; returns ``self``."""
        actions = integer_codes(demonstrations[action], action)
        counts = np.bincount(actions, minlength=self.n_actions).astype(float)
        self._probs = counts / counts.sum()
        return self

    def act(self, observation: dict[str, Any]) -> int:
        return int(self._rng.choice(self.n_actions, p=self._probs))


class CausalImitator(BatchAgent):
    """Clones ``P(A | Z)`` for a back-door-admissible observed set ``Z`` (the adjustment set).

    Conditioning the cloned policy on ``Z`` reproduces the confounding the expert responded to, so
    deployment matches the expert's reward. Unseen ``Z`` values fall back to the marginal ``P(A)``.
    """

    def __init__(self, n_actions: int, adjustment: Sequence[str], seed: int | None = None) -> None:
        self.n_actions = n_actions
        self._adjustment = list(adjustment)
        self._rng = np.random.default_rng(seed)
        self._marginal = np.ones(n_actions) / n_actions
        self._conditional: dict[tuple[int, ...], np.ndarray] = {}

    def fit(self, demonstrations: Mapping[str, np.ndarray], *, action: str) -> CausalImitator:
        """Clone ``P(A | Z)`` per observed stratum of the adjustment set; returns ``self``."""
        actions = integer_codes(demonstrations[action], action)
        marginal = np.bincount(actions, minlength=self.n_actions).astype(float)
        self._marginal = marginal / marginal.sum()
        z_columns = [integer_codes(demonstrations[z], z) for z in self._adjustment]
        counts: dict[tuple[int, ...], np.ndarray] = {}
        for i in range(len(actions)):
            key = tuple(int(column[i]) for column in z_columns)
            if key not in counts:
                counts[key] = np.zeros(self.n_actions)
            counts[key][int(actions[i])] += 1.0
        self._conditional = {key: row / row.sum() for key, row in counts.items()}
        return self

    def act(self, observation: dict[str, Any]) -> int:
        key = tuple(int(integer_codes(observation[z], z)[0]) for z in self._adjustment)
        probs = self._conditional.get(key, self._marginal)
        return int(self._rng.choice(self.n_actions, p=probs))

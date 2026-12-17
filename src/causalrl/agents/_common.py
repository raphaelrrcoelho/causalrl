"""Pieces the tabular agents share: the greedy choice, a Beta-Bernoulli posterior, a UCB1 table.

One definition each, so every agent breaks ties, updates a posterior and scores an optimistic bonus
the same way.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["BetaPosterior", "UCB1Table", "greedy_action", "state_of", "step_of"]


def state_of(observation: object) -> int:
    """The tabular state index of ``observation``: ``observation["state"]``, or a bare index.

    Every tabular agent reads its state through this, so the dict observations of the shipped
    environments and the plain integer observations of a ``Discrete``-observation Gymnasium env are
    both accepted.
    """
    if isinstance(observation, Mapping):
        return int(cast(Mapping[str, Any], observation)["state"])
    return int(cast(Any, observation))


def step_of(observation: object, horizon: int) -> int:
    """The 1-indexed decision step of ``observation`` (its 0-indexed ``"t"``), clamped to horizon.

    An observation without a step -- a bare array, or a dict with no ``"t"`` -- is at step 1.
    """
    t = cast(Mapping[str, Any], observation).get("t", 0) if isinstance(observation, Mapping) else 0
    return min(int(t) + 1, horizon)


def greedy_action(values: ArrayLike, allowed: Sequence[int] | None = None) -> int:
    """The index of the largest value, the lowest index on a tie; restricted to ``allowed``.

    A NaN value is refused rather than ranked: ``numpy.argmax`` would silently pick it (NaN
    compares as the maximum), turning a failed estimate into a decision.
    """
    scores = np.asarray(values, dtype=np.float64).reshape(-1)
    if np.isnan(scores).any():
        raise ValueError(f"cannot choose greedily among NaN action values: {scores.tolist()}")
    if allowed is None:
        return int(np.argmax(scores))
    if not allowed:
        raise ValueError("greedy_action needs at least one allowed action")
    candidates = sorted(int(a) for a in allowed)
    return candidates[int(np.argmax(scores[candidates]))]


class BetaPosterior:
    """Independent ``Beta(alpha, beta)`` posteriors over a table of cells, from a uniform prior.

    The update is the fractional Beta-Bernoulli one, ``alpha += r`` and ``beta += 1 - r`` for a
    reward ``r`` in ``[0, 1]``: exact for a Bernoulli reward, and the standard extension to a
    bounded one. A reward outside ``[0, 1]`` is refused.
    """

    def __init__(self, shape: int | tuple[int, ...]) -> None:
        self.alpha = np.ones(shape)
        self.beta = np.ones(shape)

    def sample(self, rng: np.random.Generator, index: int | tuple[int, ...] = ()) -> np.ndarray:
        """One posterior draw for every cell under ``index`` (all cells by default)."""
        return np.asarray(rng.beta(self.alpha[index], self.beta[index]), dtype=np.float64)

    def update(self, index: int | tuple[int, ...], reward: float) -> None:
        """Fold one reward into the cell at ``index``."""
        if not 0.0 <= reward <= 1.0:
            raise ValueError(f"reward must lie in [0, 1], got {reward}")
        self.alpha[index] += reward
        self.beta[index] += 1.0 - reward


class UCB1Table:
    """Per-state UCB1 statistics: counts, reward sums, and the global step for the bonus."""

    def __init__(self, n_states: int, n_actions: int) -> None:
        self.counts = np.zeros((n_states, n_actions))
        self.sums = np.zeros((n_states, n_actions))
        self.t = 1

    def act(self, state: int, rng: np.random.Generator, allowed: Sequence[int]) -> int:
        """An untried action at random if one is left, else the highest UCB1 score."""
        untried = [a for a in allowed if self.counts[state, a] == 0]
        if untried:
            return int(rng.choice(untried))
        counts = np.maximum(self.counts[state], 1.0)
        scores = self.sums[state] / counts + np.sqrt(2.0 * math.log(self.t) / counts)
        return greedy_action(scores, allowed)

    def update(self, state: int, action: int, reward: float) -> None:
        self.counts[state, action] += 1.0
        self.sums[state, action] += reward
        self.t += 1

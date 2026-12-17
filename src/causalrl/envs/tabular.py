"""A finite deterministic MDP, its exact solver, and the tabular learner the task modules compare.

:class:`TabularMDP` is the environment model the reward-shaping (:mod:`causalrl.shaping`) and
curriculum (:mod:`causalrl.curriculum`) tasks work on; :func:`value_iteration` solves one exactly
and :func:`q_learning` learns one from experience, so a shaped or curriculum-ordered learner can be
scored against both.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

__all__ = ["TabularMDP", "q_learning", "q_learning_episode", "value_iteration"]


@dataclass(frozen=True)
class TabularMDP:
    """A finite deterministic MDP: ``transitions``/``rewards`` are keyed by ``(state, action)``."""

    n_states: int
    n_actions: int
    transitions: dict[tuple[int, int], int]
    rewards: dict[tuple[int, int], float]
    terminals: frozenset[int]
    gamma: float


def value_iteration(
    mdp: TabularMDP, *, tol: float = 1e-9, max_iter: int = 1000
) -> tuple[dict[int, float], dict[int, int]]:
    """Return ``(V*, greedy optimal policy)`` for the deterministic MDP."""
    values = dict.fromkeys(range(mdp.n_states), 0.0)
    for _ in range(max_iter):
        delta = 0.0
        for s in range(mdp.n_states):
            if s in mdp.terminals:
                continue
            best = max(
                mdp.rewards[(s, a)] + mdp.gamma * values[mdp.transitions[(s, a)]]
                for a in range(mdp.n_actions)
            )
            delta = max(delta, abs(best - values[s]))
            values[s] = best
        if delta < tol:
            break
    policy: dict[int, int] = {}
    for s in range(mdp.n_states):
        if s in mdp.terminals:
            continue
        q = [
            mdp.rewards[(s, a)] + mdp.gamma * values[mdp.transitions[(s, a)]]
            for a in range(mdp.n_actions)
        ]
        policy[s] = int(np.argmax(q))
    return values, policy


def q_learning(
    mdp: TabularMDP,
    *,
    episodes: int,
    potential: Mapping[int, float] | None = None,
    alpha: float = 0.5,
    epsilon: float = 0.1,
    max_steps: int | None = None,
    seed: int | None = None,
) -> dict[int, int]:
    """Tabular epsilon-greedy Q-learning from state ``0``. With ``potential`` given, the reward is
    shaped online by ``gamma * Phi(s') - Phi(s)``. Returns the greedy policy."""
    rng = np.random.default_rng(seed)
    q = np.zeros((mdp.n_states, mdp.n_actions))
    steps_cap = max_steps if max_steps is not None else 4 * mdp.n_states
    for _ in range(episodes):
        q_learning_episode(
            mdp, q, rng, alpha=alpha, epsilon=epsilon, potential=potential, max_steps=steps_cap
        )
    return {s: int(np.argmax(q[s])) for s in range(mdp.n_states) if s not in mdp.terminals}


def q_learning_episode(
    mdp: TabularMDP,
    q: np.ndarray,
    rng: np.random.Generator,
    *,
    alpha: float,
    epsilon: float,
    potential: Mapping[int, float] | None = None,
    max_steps: int,
) -> None:
    """Run one epsilon-greedy Q-learning episode from state ``0``, updating ``q`` in place.

    The shared step of :func:`q_learning` and :func:`causalrl.curriculum.curriculum_q_learning`
    (which carries one ``q`` table across a sequence of tasks).
    """
    s = 0
    for _ in range(max_steps):
        if s in mdp.terminals:
            break
        explore = rng.random() < epsilon
        a = int(rng.integers(0, mdp.n_actions)) if explore else int(np.argmax(q[s]))
        s_next = mdp.transitions[(s, a)]
        reward = mdp.rewards[(s, a)]
        if potential is not None:
            reward = reward + mdp.gamma * potential[s_next] - potential[s]
        bootstrap = 0.0 if s_next in mdp.terminals else float(np.max(q[s_next]))
        q[s, a] += alpha * (reward + mdp.gamma * bootstrap - q[s, a])
        s = s_next

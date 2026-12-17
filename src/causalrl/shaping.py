"""Causal reward shaping (taxonomy Task 8).

Potential-based reward shaping adds ``F(s, s') = gamma * Phi(s') - Phi(s)`` to the reward. For any
potential ``Phi`` this leaves the optimal policy unchanged (Ng, Harada & Russell 1999). Using the
causal optimal value ``V*`` as the potential turns a sparse reward dense, so a learner reaches the
optimal policy far faster, without changing what is optimal.

Faithful to A. Ng, D. Harada, S. Russell, *Policy Invariance Under Reward Transformations: Theory
and Application to Reward Shaping*, ICML 1999. No external code is ported.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from causalrl.envs.tabular import TabularMDP, q_learning, value_iteration

# TabularMDP, value_iteration and q_learning moved to causalrl.envs.tabular in 3.1 and are imported
# back so ``from causalrl.shaping import TabularMDP`` keeps working.
__all__ = [
    "TabularMDP",
    "apply_potential_shaping",
    "causal_potential",
    "q_learning",
    "value_iteration",
]


def causal_potential(mdp: TabularMDP) -> dict[int, float]:
    """The ideal (causal) shaping potential: ``V*`` with terminal states pinned to ``0`` (the
    condition under which potential shaping is policy-invariant for episodic tasks)."""
    values, _ = value_iteration(mdp)
    return {s: (0.0 if s in mdp.terminals else values[s]) for s in range(mdp.n_states)}


def apply_potential_shaping(mdp: TabularMDP, potential: Mapping[int, float]) -> TabularMDP:
    """Return a new MDP with ``rewards[s, a] += gamma * Phi(s') - Phi(s)`` (policy-invariant)."""
    shaped = dict(mdp.rewards)
    for (s, a), s_next in mdp.transitions.items():
        shaped[(s, a)] = mdp.rewards[(s, a)] + mdp.gamma * potential[s_next] - potential[s]
    return replace(mdp, rewards=shaped)

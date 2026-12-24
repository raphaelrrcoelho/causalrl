"""Causal dynamics: the graph of a factored MDP's transitions, and what it tells a policy.

Most of :mod:`causalrl` asks a causal question *about* a decision -- is this effect identified,
does this policy's improvement survive confounding. This package asks one about the *environment*:
which state coordinates drive which, which ones the action reaches, and which ones the reward
depends on. The answers feed straight into training:

* :func:`learn_dynamics_graph` -- the two-slice graph ``(s_t, a_t) -> (s_{t+1}, r_t)`` from logged
  :class:`FactoredTransitions`, one conditional-independence test per candidate edge.
* :func:`partition_state` -- controllable vs. not, reward-relevant vs. not; the reward-relevant
  coordinates are the action-sufficient state, and :class:`CausalStateAbstraction` wraps a
  Gymnasium env down to them.
* :func:`fit_dynamics_model` -- an additive-noise mechanism per output on that graph, with
  abduction and counterfactuals; :mod:`causalrl.augment` turns it into extra training data.
* :func:`localize_dynamics_shift` -- given logs from two environments, which of those mechanisms
  differ between them.

The environment :class:`~causalrl.envs.suite.factored.DistractorReachEnv` has one coordinate of
every kind and exposes its true graph, for checking the learner against ground truth.
"""

from causalrl.data.transitions import FactoredTransitions, collect_transitions
from causalrl.dynamics.abstraction import CausalStateAbstraction, StatePartition, partition_state
from causalrl.dynamics.graph import REWARD, DynamicsGraph, EdgeTest, learn_dynamics_graph
from causalrl.dynamics.model import AdditiveNoiseDynamics, fit_dynamics_model
from causalrl.dynamics.shift import localize_dynamics_shift

__all__ = [
    "REWARD",
    "AdditiveNoiseDynamics",
    "CausalStateAbstraction",
    "DynamicsGraph",
    "EdgeTest",
    "FactoredTransitions",
    "StatePartition",
    "collect_transitions",
    "fit_dynamics_model",
    "learn_dynamics_graph",
    "localize_dynamics_shift",
    "partition_state",
]

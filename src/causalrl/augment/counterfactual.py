"""Counterfactual-action augmentation: what each logged transition would have been under other
actions.

Lu, Huang, Wang, Hernández-Lobato, Zhang & Schölkopf, *Sample-Efficient Reinforcement Learning via
Counterfactual-Based Data Augmentation*, NeurIPS 2020 Offline RL workshop (arXiv:2012.09092). Fit a
structural model of the dynamics, abduct each logged transition's noise, and replay it under an
action that was not taken -- Pearl's abduction-action-prediction, one step at a time. A logged
dataset that only ever tried one action per state becomes one that tried them all, *with the same
exogenous luck*, which is a far tighter comparison than a fresh model sample.

The augmentation is only as good as the model, and the model cannot certify itself. Two facts keep
the damage contained, and both are enforced here rather than left to the caller:

* An output whose mechanism does not read the action is replayed **exactly** -- same parents, same
  noise, so the same value -- however badly it was fit. Only outputs with an action parent are
  actually imagined.
* Those outputs are gated on the model's cross-fitted held-out ``R^2``
  (:attr:`~causalrl.dynamics.AdditiveNoiseDynamics.fidelity`): below ``min_r2`` the call refuses,
  naming the mechanism, instead of handing a learner made-up transitions that look like data.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from causalrl.dynamics.graph import REWARD, next_name
from causalrl.dynamics.model import AdditiveNoiseDynamics
from causalrl.dynamics.transitions import FactoredTransitions, FloatArray, IntArray

__all__ = [
    "LowFidelityError",
    "action_dependent_outputs",
    "counterfactual_actions",
    "counterfactual_outcomes",
]

ActionSampler = Callable[[FloatArray, np.random.Generator], FloatArray]


class LowFidelityError(ValueError):
    """A mechanism the counterfactual must imagine fits the held-out data too poorly to trust."""


def action_dependent_outputs(model: AdditiveNoiseDynamics) -> tuple[str, ...]:
    """Outputs whose mechanism reads an action: the only ones a counterfactual action changes."""
    acts = set(model.graph.action_names)
    return tuple(o for o in model.graph.outputs if model.graph.parents[o] & acts)


def counterfactual_actions(
    data: FactoredTransitions,
    model: AdditiveNoiseDynamics,
    *,
    min_r2: float | None = 0.5,
    n_samples: int = 1,
    sampler: ActionSampler | None = None,
    include_factual: bool = False,
    seed: int | None = None,
) -> FactoredTransitions:
    """Every logged transition replayed under alternative actions, with its own abducted noise.

    Discrete actions: each row is replayed under *every other* action level (``n_actions - 1``
    counterfactual rows per logged row; ``n_samples`` is ignored). Continuous actions: ``n_samples``
    rows each, actions drawn by ``sampler(states, rng) -> (n, d_a)``, by default a uniform draw
    over the logged action range per coordinate -- the region the model has seen. ``min_r2=None``
    disables the fidelity gate (see the module docstring for why it exists).
    """
    if data.state_names != model.graph.state_names or data.discrete != model.discrete:
        raise ValueError("data and model disagree on the state coordinates or the action type")
    imagined = action_dependent_outputs(model)
    if not imagined:
        raise ValueError(
            "no output's mechanism reads the action, so every counterfactual equals the logged "
            "transition: there is nothing to augment."
        )
    if min_r2 is not None:
        weak = [o for o in imagined if model.fidelity[o] < min_r2]
        if weak:
            detail = ", ".join(f"{o} (R^2={model.fidelity[o]:.2f})" for o in weak)
            raise LowFidelityError(
                f"counterfactuals would be imagined through poorly fit mechanisms: {detail} < "
                f"min_r2={min_r2}. Refit with richer features, collect more data, or pass "
                "min_r2=None to accept them knowingly."
            )

    rng = np.random.default_rng(seed)
    pieces: list[FactoredTransitions] = [data] if include_factual else []
    if data.discrete:
        assert data.n_actions is not None
        logged = np.asarray(data.actions, dtype=np.int64)
        for shift in range(1, data.n_actions):
            alt: IntArray = (logged + shift) % data.n_actions
            pieces.append(model.counterfactual(data, alt))
    else:
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        acts = np.asarray(data.actions, dtype=np.float64)
        lo, hi = acts.min(axis=0), acts.max(axis=0)

        def uniform(states: FloatArray, g: np.random.Generator) -> FloatArray:
            return g.uniform(lo, hi, size=(states.shape[0], acts.shape[1]))

        draw = sampler or uniform
        for _ in range(n_samples):
            alt_c: FloatArray = np.asarray(draw(data.states, rng), dtype=np.float64)
            pieces.append(model.counterfactual(data, alt_c))
    out = pieces[0]
    for p in pieces[1:]:
        out = out.concat(p)
    return out


def counterfactual_outcomes(
    data: FactoredTransitions, model: AdditiveNoiseDynamics, actions: IntArray | FloatArray
) -> dict[str, NDArray[np.float64]]:
    """Counterfactual next state and reward of each row under ``actions``, keyed by output name."""
    cf = model.counterfactual(data, actions)
    out = {next_name(s): cf.next_states[:, i] for i, s in enumerate(data.state_names)}
    out[REWARD] = cf.rewards
    return out

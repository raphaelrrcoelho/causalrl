from typing import Any

import numpy as np

from causalrl.agents._common import BetaPosterior, greedy_action
from causalrl.agents.base import Agent


class NaiveThompsonSampling(Agent):
    """Beta-Bernoulli Thompson sampling, one posterior per arm. Ignores intuition,
    so it cannot distinguish the arms (their interventional means are equal).

    Rewards must lie in ``[0, 1]``; see :class:`~causalrl.agents._common.BetaPosterior` for the
    update.

    Sampling uses a per-instance ``numpy.random.Generator`` seeded from ``seed``, so two
    agents with different seeds draw independent action sequences and a fixed seed is
    reproducible regardless of global RNG state.
    """

    def __init__(self, n_arms: int, seed: int | None = None) -> None:
        self.n_arms = n_arms
        self._posterior = BetaPosterior(n_arms)
        self._rng = np.random.default_rng(seed)

    def act(self, observation: dict[str, Any]) -> int:
        return greedy_action(self._posterior.sample(self._rng))

    def update(self, observation: dict[str, Any], action: int, reward: float) -> None:
        self._posterior.update(action, reward)


class CausalThompsonSampling(Agent):
    """Thompson sampling with one Beta posterior per (intuition, arm) cell.

    Conditioning on the observed confounder proxy `intuition` de-confounds the choice,
    letting the agent learn the lucky arm for each intuition value.

    Sampling uses a per-instance ``numpy.random.Generator`` seeded from ``seed`` (see
    :class:`NaiveThompsonSampling` for the reproducibility contract).
    """

    def __init__(self, n_arms: int, n_contexts: int, seed: int | None = None) -> None:
        self.n_arms = n_arms
        self.n_contexts = n_contexts
        self._posterior = BetaPosterior((n_contexts, n_arms))
        self._rng = np.random.default_rng(seed)

    def act(self, observation: dict[str, Any]) -> int:
        return greedy_action(self._posterior.sample(self._rng, int(observation["intuition"])))

    def update(self, observation: dict[str, Any], action: int, reward: float) -> None:
        self._posterior.update((int(observation["intuition"]), action), reward)

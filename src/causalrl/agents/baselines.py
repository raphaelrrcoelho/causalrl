from typing import Any

import numpy as np

from causalrl.agents._common import UCB1Table, greedy_action, state_of
from causalrl.agents.base import Agent, BatchAgent
from causalrl.data.dataset import ConfoundedTrajectoryDataset


class OnlineOnlyUCB(Agent):
    """UCB1 per state, ignoring any offline data. The 'learn from scratch online' baseline."""

    def __init__(self, n_states: int, n_actions: int, seed: int | None = None) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self._ucb = UCB1Table(n_states, n_actions)
        self._rng = np.random.default_rng(seed)

    def ingest_offline(self, dataset: ConfoundedTrajectoryDataset) -> None:
        """No-op: this baseline ignores offline data by design."""

    def act(self, observation: dict[str, Any]) -> int:
        return self._ucb.act(state_of(observation), self._rng, range(self.n_actions))

    def update(self, observation: dict[str, Any], action: int, reward: float) -> None:
        self._ucb.update(state_of(observation), action, reward)


class NaiveOffline(BatchAgent):
    """Fits E[R|s,a] from the logs as if unconfounded and acts greedily. Provably biased
    under confounding — the cautionary baseline."""

    def __init__(self, n_states: int, n_actions: int) -> None:
        self.n_states = n_states
        self.n_actions = n_actions
        self._mean = np.zeros((n_states, n_actions))

    def ingest_offline(self, dataset: ConfoundedTrajectoryDataset) -> None:
        for s in range(self.n_states):
            for a in range(self.n_actions):
                self._mean[s, a] = dataset.mean_reward(s, a)

    def act(self, observation: dict[str, Any]) -> int:
        return greedy_action(self._mean[state_of(observation)])

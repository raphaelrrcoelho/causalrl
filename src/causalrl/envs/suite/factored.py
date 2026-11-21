"""A factored-state control task with one state coordinate of every causal kind.

Built to isolate what :mod:`causalrl.dynamics` claims: that the dynamics graph sorts a state into
what a policy needs and what it does not, and that dropping the rest costs nothing and can buy
robustness. The state vector is ``(x, wind, lamp, shadow, d_0, ..., d_{k-1})``:

========== ===================================================== ==============================
coordinate mechanism (``e`` independent standard normal)           kind
========== ===================================================== ==============================
``x``      ``0.9 x + 0.25 (a - 1) + 0.3 wind + 0.1 e``            controllable, reward-relevant
``wind``   ``0.8 wind + 0.3 e``                                   uncontrollable, reward-relevant
``lamp``   ``0.7 lamp + 0.5 (a - 1) + 0.1 e``                     controllable, irrelevant
``shadow`` ``shadow_coef * x + 0.1 e``                            controllable, irrelevant
``d_i``    ``0.9 d_i + 0.5 e``                                    noise
========== ===================================================== ==============================

with reward ``r = -(x - 1)**2 + 0.1 e`` and actions ``{0: left, 1: stay, 2: right}``. With
``clip=True`` the ``x`` update is clipped to ``[-2, 2]``: still the same graph, but a mechanism a
low-order regression misfits at the walls -- the case that separates the edge tests.

``shadow`` is the interesting one. It tracks ``x``, so it predicts reward almost as well as ``x``
does -- but it is a *child* of ``x``, not a parent of anything that matters, and a learner that
leans on it breaks when its mechanism changes (``shadow_coef=-1.0`` at deployment). The dynamics
graph tells the two apart because ``reward`` is independent of ``shadow`` given ``x``.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from causalrl.dynamics.graph import DynamicsGraph

__all__ = ["DistractorReachEnv"]


class DistractorReachEnv(gym.Env[NDArray[np.float64], np.int64]):
    """Steer ``x`` to 1 against the wind while a lamp, a shadow and distractors fill the state."""

    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012

    def __init__(
        self,
        *,
        n_distractors: int = 3,
        horizon: int = 50,
        shadow_coef: float = 1.0,
        clip: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if n_distractors < 0 or horizon <= 0:
            raise ValueError("n_distractors must be >= 0 and horizon > 0")
        self.n_distractors = n_distractors
        self.horizon = horizon
        self.shadow_coef = shadow_coef
        self.clip = clip
        self.state_names: tuple[str, ...] = (
            "x",
            "wind",
            "lamp",
            "shadow",
            *(f"d{i}" for i in range(n_distractors)),
        )
        d = len(self.state_names)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(d,), dtype=np.float64)
        self.action_space = gym.spaces.Discrete(3)
        self._rng = np.random.default_rng(seed)
        self._state = np.zeros(d)
        self._t = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        s = np.zeros(len(self.state_names))
        s[0] = self._rng.uniform(-2.0, 2.0)
        s[1] = self._rng.normal(0.0, 0.5)
        s[2] = self._rng.normal(0.0, 0.5)
        s[3] = self.shadow_coef * s[0] + 0.1 * self._rng.normal()
        s[4:] = self._rng.normal(0.0, 1.0, size=self.n_distractors)
        self._state = s
        self._t = 0
        return s.copy(), {}

    def step(
        self, action: np.int64 | int
    ) -> tuple[NDArray[np.float64], float, bool, bool, dict[str, Any]]:
        a = int(action)
        if a not in (0, 1, 2):
            raise ValueError(f"action must be 0, 1 or 2; got {action}")
        s = self._state
        e = self._rng.normal(size=len(s) + 1)
        x, wind, lamp = s[0], s[1], s[2]
        reward = -((x - 1.0) ** 2) + 0.1 * e[-1]
        nxt = np.empty_like(s)
        x_next = (1.0 if self.clip else 0.9) * x + 0.25 * (a - 1) + 0.3 * wind + 0.1 * e[0]
        nxt[0] = np.clip(x_next, -2.0, 2.0) if self.clip else x_next
        nxt[1] = 0.8 * wind + 0.3 * e[1]
        nxt[2] = 0.7 * lamp + 0.5 * (a - 1) + 0.1 * e[2]
        nxt[3] = self.shadow_coef * x + 0.1 * e[3]
        nxt[4:] = 0.9 * s[4:] + 0.5 * e[4:-1]
        self._state = nxt
        self._t += 1
        return nxt.copy(), float(reward), False, self._t >= self.horizon, {}

    def true_graph(self) -> DynamicsGraph:
        """The dynamics graph the mechanisms above define."""
        parents: dict[str, list[str]] = {
            "x": ["x", "wind", "a"],
            "wind": ["wind"],
            "lamp": ["lamp", "a"],
            "shadow": ["x"],
            "reward": ["x"],
        }
        for i in range(self.n_distractors):
            parents[f"d{i}"] = [f"d{i}"]
        return DynamicsGraph.from_parents(self.state_names, ("a",), parents)

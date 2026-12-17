from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import gymnasium as gym
from gymnasium.utils import seeding

if TYPE_CHECKING:
    from causalrl.scm.scm import StructuralCausalModel


class CausalEnv(gym.Env):  # type: ignore[type-arg]
    """Base class for environments backed by a StructuralCausalModel.

    Subclasses define how SCM samples map to (observation, reward) and which node is the
    action. The SCM is available as `self.scm` for see/do/counterfactual queries.
    """

    def __init__(self, scm: StructuralCausalModel) -> None:
        super().__init__()
        self.scm = scm


class ConfoundedMDP(gym.Env):  # type: ignore[type-arg]
    """Finite-horizon tabular MDP whose logging policy depends on an unobserved confounder.

    Subclasses set `n_states`, `n_actions`, `horizon`, draw a fresh UC per episode in
    `reset`, and implement step dynamics. `behavior_policy` is the UC-dependent logging
    policy used to generate offline data; it may read the per-episode UC via `self`. Each step
    reports the hidden confounders under ``info["confounders"]``.

    A sibling of :class:`CausalEnv`, not a subclass: a confounded MDP is defined by its dynamics
    and behavior policy, not by an explicit SCM, so it does not claim the ``scm`` a ``CausalEnv``
    carries. ``scm`` stays as a ``None`` attribute for code that probes for one (the
    :class:`~causalrl.envs.wrapper.CausalEnvWrapper` handles ``None``).
    """

    n_states: int
    n_actions: int
    horizon: int
    scm: StructuralCausalModel | None = None

    @abstractmethod
    def behavior_policy(self, observation: dict[str, int]) -> int:
        """The (confounded) logging policy. May depend on the hidden per-episode UC."""


def seed_np_random(env: gym.Env[Any, Any], seed: int | None) -> None:
    """Seed ``env.np_random`` at construction exactly as ``env.reset(seed=seed)`` would.

    The numpy-backed suite environments draw from gymnasium's own generator, so a later
    ``reset(seed=...)`` reseeds it with no per-environment code and wrappers that read
    ``np_random`` see the stream actually in use. With ``seed=None`` the generator is left for
    gymnasium to create from fresh entropy on first use.
    """
    if seed is not None:
        env.np_random = seeding.np_random(seed)[0]

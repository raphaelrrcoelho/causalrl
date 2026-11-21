"""Factored transitions: logged ``(s, a, r, s')`` with named state and action coordinates.

Everything in :mod:`causalrl.dynamics` reads this one type. A factored-MDP method needs to know
which *coordinate* of the state is which -- the dynamics graph has an edge per coordinate pair --
so it cannot work on an opaque observation, and it needs the action as a separate input rather
than baked into a state index. :class:`FactoredTransitions` is the smallest type that carries both.

Actions are either **discrete** (an ``(n,)`` integer array, one categorical action node named
``"a"`` by default) or **continuous** (an ``(n, d_a)`` float array, one node per coordinate). The
distinction matters to the tests and models downstream: a discrete action enters a regression as
a one-hot *group* and is tested for an edge as one unit, never coordinate by coordinate.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["FactoredTransitions", "collect_transitions"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _default_names(prefix: str, k: int) -> tuple[str, ...]:
    return tuple(f"{prefix}{i}" for i in range(k))


@dataclass(frozen=True)
class FactoredTransitions:
    """Aligned columns of logged transitions, with names for every state and action coordinate.

    ``states`` and ``next_states`` are ``(n, d_s)``. ``actions`` is ``(n,)`` integers (discrete,
    ``n_actions`` levels) or ``(n, d_a)`` floats (continuous). ``rewards`` is ``(n,)``. ``dones``
    marks transitions that end an episode; nothing here bootstraps through them, but augmentation
    must carry them along so a downstream learner does not.
    """

    states: FloatArray
    actions: IntArray | FloatArray
    rewards: FloatArray
    next_states: FloatArray
    dones: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, dtype=bool))
    state_names: tuple[str, ...] = ()
    action_names: tuple[str, ...] = ()
    n_actions: int | None = None

    def __post_init__(self) -> None:
        states = np.asarray(self.states, dtype=np.float64)
        next_states = np.asarray(self.next_states, dtype=np.float64)
        if states.ndim == 1:
            states = states[:, None]
        if next_states.ndim == 1:
            next_states = next_states[:, None]
        if states.ndim != 2 or states.shape != next_states.shape:
            raise ValueError(
                f"states and next_states must be matching (n, d_s) arrays; got {states.shape} "
                f"and {next_states.shape}"
            )
        n, d_s = states.shape
        rewards = np.asarray(self.rewards, dtype=np.float64).reshape(-1)
        if rewards.shape != (n,):
            raise ValueError(f"rewards must have shape ({n},); got {rewards.shape}")

        raw_actions = np.asarray(self.actions)
        if raw_actions.ndim == 1 and np.issubdtype(raw_actions.dtype, np.integer):
            actions: IntArray | FloatArray = raw_actions.astype(np.int64)
            if n and int(actions.min()) < 0:
                raise ValueError("discrete actions must be non-negative integers")
            n_actions = self.n_actions
            if n_actions is None:
                n_actions = int(actions.max()) + 1 if n else 0
            elif n and int(actions.max()) >= n_actions:
                raise ValueError(
                    f"actions contain {int(actions.max())}, outside n_actions={n_actions}"
                )
            action_names = self.action_names or ("a",)
            if len(action_names) != 1:
                raise ValueError("a discrete action is one node: give exactly one action name")
        else:
            actions = raw_actions.astype(np.float64)
            if actions.ndim == 1:
                actions = actions[:, None]
            if actions.ndim != 2:
                raise ValueError(f"continuous actions must be (n, d_a); got {actions.shape}")
            if self.n_actions is not None:
                raise ValueError("n_actions applies only to discrete (integer) actions")
            n_actions = None
            action_names = self.action_names or _default_names("a", actions.shape[1])
            if len(action_names) != actions.shape[1]:
                raise ValueError(
                    f"{len(action_names)} action names for {actions.shape[1]} action coordinates"
                )
        if actions.shape[0] != n:
            raise ValueError(f"actions have {actions.shape[0]} rows, states have {n}")

        dones = np.asarray(self.dones, dtype=bool).reshape(-1)
        if dones.size == 0:
            dones = np.zeros(n, dtype=bool)
        if dones.shape != (n,):
            raise ValueError(f"dones must have shape ({n},); got {dones.shape}")

        state_names = self.state_names or _default_names("s", d_s)
        if len(state_names) != d_s:
            raise ValueError(f"{len(state_names)} state names for {d_s} state coordinates")
        reserved = {"reward"}
        names = [*state_names, *action_names]
        if len(set(names)) != len(names) or reserved & set(names):
            raise ValueError(
                "state and action names must be unique and must not use the reserved name "
                f"'reward'; got {names}"
            )

        object.__setattr__(self, "states", states)
        object.__setattr__(self, "next_states", next_states)
        object.__setattr__(self, "rewards", rewards)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "dones", dones)
        object.__setattr__(self, "state_names", tuple(state_names))
        object.__setattr__(self, "action_names", tuple(action_names))
        object.__setattr__(self, "n_actions", n_actions)

    # ------------------------------------------------------------------ shape helpers

    def __len__(self) -> int:
        return int(self.states.shape[0])

    @property
    def discrete(self) -> bool:
        """Whether the action is one categorical node (integer actions)."""
        return self.n_actions is not None

    @property
    def state_dim(self) -> int:
        return int(self.states.shape[1])

    def action_design(self, actions: IntArray | FloatArray | None = None) -> FloatArray:
        """The action columns as regression inputs: one-hot for discrete, raw for continuous.

        The one-hot drops no level (no intercept is folded in here), so a model that adds its own
        intercept must regularise -- the ridge models in this package do.
        """
        a = self.actions if actions is None else actions
        if self.discrete:
            assert self.n_actions is not None
            codes = np.asarray(a, dtype=np.int64).reshape(-1)
            out = np.zeros((codes.size, self.n_actions), dtype=np.float64)
            out[np.arange(codes.size), codes] = 1.0
            return out
        arr = np.asarray(a, dtype=np.float64)
        return arr[:, None] if arr.ndim == 1 else arr

    def subset(self, index: NDArray[np.int64] | NDArray[np.bool_]) -> FactoredTransitions:
        """The rows selected by ``index``, with names and action levels preserved."""
        return FactoredTransitions(
            states=self.states[index],
            actions=self.actions[index],
            rewards=self.rewards[index],
            next_states=self.next_states[index],
            dones=self.dones[index],
            state_names=self.state_names,
            action_names=self.action_names,
            n_actions=self.n_actions,
        )

    def concat(self, other: FactoredTransitions) -> FactoredTransitions:
        """Rows of ``self`` followed by rows of ``other`` (names and action type must agree)."""
        if (
            other.state_names != self.state_names
            or other.action_names != self.action_names
            or other.n_actions != self.n_actions
        ):
            raise ValueError("cannot concatenate transitions with different names or action types")
        actions: IntArray | FloatArray
        if self.discrete:
            actions = np.concatenate([self.actions, other.actions]).astype(np.int64)
        else:
            actions = np.concatenate([self.actions, other.actions]).astype(np.float64)
        return FactoredTransitions(
            states=np.concatenate([self.states, other.states]),
            actions=actions,
            rewards=np.concatenate([self.rewards, other.rewards]),
            next_states=np.concatenate([self.next_states, other.next_states]),
            dones=np.concatenate([self.dones, other.dones]),
            state_names=self.state_names,
            action_names=self.action_names,
            n_actions=self.n_actions,
        )


def collect_transitions(
    env: Any,
    n: int,
    *,
    policy: Callable[[FloatArray], Any] | None = None,
    seed: int | None = None,
    state_names: Sequence[str] = (),
    action_names: Sequence[str] = (),
) -> FactoredTransitions:
    """Roll a Gymnasium env with a vector (``Box``) observation for ``n`` steps and log the steps.

    ``policy`` maps an observation to an action; ``None`` samples ``env.action_space`` uniformly,
    which is what structure learning wants -- an exploratory policy that does not depend on the
    state cannot open a back-door path from a state coordinate through the action. A state-dependent
    logging policy is fine for the dynamics graph (the action is conditioned on in every test) but
    say so if you swap one in: the graph is only as good as the logged support.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    action_space = env.action_space
    action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    states: list[FloatArray] = []
    nexts: list[FloatArray] = []
    actions: list[Any] = []
    rewards: list[float] = []
    dones: list[bool] = []
    for _ in range(n):
        x = np.asarray(obs, dtype=np.float64).reshape(-1)
        action = action_space.sample() if policy is None else policy(x)
        obs, reward, terminated, truncated, _ = env.step(action)
        states.append(x)
        nexts.append(np.asarray(obs, dtype=np.float64).reshape(-1))
        actions.append(action)
        rewards.append(float(reward))
        dones.append(bool(terminated))
        if terminated or truncated:
            obs, _ = env.reset()
    discrete = hasattr(action_space, "n")
    action_array: IntArray | FloatArray
    if discrete:
        action_array = np.asarray(actions, dtype=np.int64)
    else:
        action_array = np.asarray(actions, dtype=np.float64).reshape(n, -1)
    return FactoredTransitions(
        states=np.stack(states),
        actions=action_array,
        rewards=np.asarray(rewards),
        next_states=np.stack(nexts),
        dones=np.asarray(dones),
        state_names=tuple(state_names),
        action_names=tuple(action_names),
        n_actions=int(action_space.n) if discrete else None,
    )

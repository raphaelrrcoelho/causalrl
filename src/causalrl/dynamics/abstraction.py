"""State abstraction read off the dynamics graph: which coordinates a policy actually needs.

Two closures over the two-slice graph sort every state coordinate:

* **reward-relevant** -- an ancestor of a future reward. Start from the state parents of
  ``reward`` and close under "is a state parent of ``s'_k`` for a relevant ``k``".
* **controllable** -- a descendant of an action. Start from the coordinates whose next value has an
  action parent and close under "has a controllable state parent".

The reward-relevant set is the **action-sufficient state**: its coordinates' next values depend only
on themselves and the action (that is what closure means), and the reward depends only on them and
the action, so they form a self-contained MDP. Its optimal policy is optimal for the full one and
its ``Q*`` equals the full ``Q*`` -- a model-irrelevance abstraction (Li, Walsh & Littman, ISAIM
2006). Everything outside it can be dropped without loss; a coordinate the policy *would* have used
anyway is a spurious correlate, and dropping it is what makes the policy robust when that
correlate's mechanism changes.

The four-way split (controllable or not x reward-relevant or not) is the one of Wang et al.,
*Denoised MDPs*, ICML 2022; the minimal sufficient set is the *action-sufficient state
representation* of Huang, Lu et al., ICML 2022, and the causal state abstraction of Wang, Xiao, Xu,
Zhu & Stone, *Causal Dynamics Learning for Task-Independent State Abstraction*, ICML 2022 -- here
for fully observed factored states, where it is exact given the graph.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from causalrl.dynamics.graph import REWARD, DynamicsGraph

__all__ = ["CausalStateAbstraction", "StatePartition", "partition_state"]


@dataclass(frozen=True)
class StatePartition:
    """Every state coordinate, sorted by whether an action reaches it and whether it reaches reward.

    Each tuple keeps the graph's coordinate order. ``sufficient`` (controllable-relevant plus
    uncontrollable-relevant) is the action-sufficient state; ``indices`` gives its positions in the
    original observation vector.
    """

    state_names: tuple[str, ...]
    controllable_relevant: tuple[str, ...]
    uncontrollable_relevant: tuple[str, ...]
    controllable_irrelevant: tuple[str, ...]
    irrelevant: tuple[str, ...]

    @property
    def sufficient(self) -> tuple[str, ...]:
        keep = {*self.controllable_relevant, *self.uncontrollable_relevant}
        return tuple(s for s in self.state_names if s in keep)

    @property
    def indices(self) -> tuple[int, ...]:
        keep = set(self.sufficient)
        return tuple(i for i, s in enumerate(self.state_names) if s in keep)

    @property
    def dropped(self) -> tuple[str, ...]:
        keep = set(self.sufficient)
        return tuple(s for s in self.state_names if s not in keep)

    def summary(self) -> str:
        def fmt(xs: tuple[str, ...]) -> str:
            return ", ".join(xs) or "-"

        return "\n".join(
            [
                f"StatePartition: keep {len(self.sufficient)} of {len(self.state_names)}",
                f"  controllable, reward-relevant  : {fmt(self.controllable_relevant)}",
                f"  uncontrollable, reward-relevant: {fmt(self.uncontrollable_relevant)}",
                f"  controllable, irrelevant       : {fmt(self.controllable_irrelevant)}",
                f"  irrelevant (noise)             : {fmt(self.irrelevant)}",
            ]
        )

    def __str__(self) -> str:
        return self.summary()


def _closure(graph: DynamicsGraph, seed: set[str], *, forward: bool) -> set[str]:
    """Close ``seed`` under state-parent edges: backwards (ancestors) or forwards (descendants)."""
    out = set(seed)
    changed = True
    while changed:
        changed = False
        for s in graph.state_names:
            pa = graph.state_parents(s)
            if forward:
                if s not in out and pa & out:
                    out.add(s)
                    changed = True
            elif s in out and not pa <= out:
                out |= pa
                changed = True
    return out


def partition_state(graph: DynamicsGraph) -> StatePartition:
    """Sort the graph's state coordinates into the four controllable x relevant classes."""
    relevant = _closure(graph, set(graph.state_parents(REWARD)), forward=False)
    acts = set(graph.action_names)
    directly = {s for s in graph.state_names if graph.parents_of(s) & acts}
    controllable = _closure(graph, directly, forward=True)

    def pick(c: bool, r: bool) -> tuple[str, ...]:
        return tuple(
            s for s in graph.state_names if (s in controllable) == c and (s in relevant) == r
        )

    return StatePartition(
        state_names=graph.state_names,
        controllable_relevant=pick(True, True),
        uncontrollable_relevant=pick(False, True),
        controllable_irrelevant=pick(True, False),
        irrelevant=pick(False, False),
    )


class CausalStateAbstraction(gym.ObservationWrapper[Any, Any, Any]):
    """Project a vector observation onto the coordinates a policy needs.

    Wrap any Gymnasium env with a 1-D ``Box`` observation; the wrapped env's observation is the
    sub-vector at ``keep`` (positions in the original vector). Build it from a learned graph with
    :meth:`from_graph`, or from a :class:`StatePartition`. Any RL library that trains on a Gymnasium
    env -- Stable-Baselines3, CleanRL, d3rlpy's online loop -- trains on the abstraction unchanged.
    """

    def __init__(self, env: gym.Env[Any, Any], keep: Sequence[int]) -> None:
        super().__init__(env)
        space = env.observation_space
        if not isinstance(space, gym.spaces.Box) or len(space.shape) != 1:
            raise TypeError(
                f"CausalStateAbstraction needs a 1-D Box observation space; got {space}"
            )
        keep_idx = np.asarray(list(keep), dtype=np.int64)
        if keep_idx.size == 0:
            raise ValueError(
                "nothing to keep: the graph says no state coordinate reaches the reward, so the "
                "optimal policy is open-loop. Act without a state rather than wrap an empty one."
            )
        if int(keep_idx.min()) < 0 or int(keep_idx.max()) >= space.shape[0]:
            raise ValueError(f"keep indices {keep_idx.tolist()} out of range for {space.shape}")
        self.keep: tuple[int, ...] = tuple(int(i) for i in keep_idx)
        self._idx = keep_idx
        self.observation_space = gym.spaces.Box(
            low=space.low[keep_idx], high=space.high[keep_idx], dtype=space.dtype.type
        )

    @classmethod
    def from_partition(
        cls, env: gym.Env[Any, Any], partition: StatePartition
    ) -> CausalStateAbstraction:
        return cls(env, partition.indices)

    @classmethod
    def from_graph(cls, env: gym.Env[Any, Any], graph: DynamicsGraph) -> CausalStateAbstraction:
        return cls(env, partition_state(graph).indices)

    def observation(self, observation: Any) -> Any:
        return np.asarray(observation)[self._idx]

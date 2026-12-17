"""CoDA: counterfactual data augmentation by swapping causally independent sub-processes.

Pitis, Creager & Garg, *Counterfactual Data Augmentation using Locally Factored Dynamics*, NeurIPS
2020. If the dynamics graph splits into connected components -- groups of inputs and outputs with
no edge between groups -- the transition kernel factorises over them,

    P(s', r | s, a) = prod_c P(s'_c, r_c | s_c, a_c),

and so the pieces of two logged transitions can be recombined: take component ``c`` from one and
every other component from another, and the result is a transition the true dynamics could have
produced, from a state that may never have been logged. Nothing is *fitted*, so nothing can be
misfit; the only thing the swap trusts is the graph. A missing edge between two components is
exactly the failure mode -- the swap then pairs inputs with outputs they did not generate.

This implementation uses one *global* graph (CoDA's local, per-state factorisation is the
generalisation). The reward is a node like any other: it joins the component of its parents, so a
swap never moves a reward away from the inputs that produced it. With ``reward_fn`` the reward is
recomputed instead, which frees the swap to cross reward-relevant components -- the configuration
CoDA itself ran in.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from causalrl._typing import FloatArray
from causalrl.data.transitions import FactoredTransitions
from causalrl.dynamics.graph import REWARD, DynamicsGraph, next_name

__all__ = ["Component", "coda_augment", "independent_components"]

RewardFn = Callable[[FloatArray, NDArray[np.int64] | FloatArray, FloatArray], FloatArray]


@dataclass(frozen=True)
class Component:
    """One connected piece of the dynamics graph: the inputs and outputs that move together."""

    states: tuple[str, ...]  # state coordinates whose time-t value belongs here
    next_states: tuple[str, ...]  # state coordinates whose t+1 value belongs here
    actions: tuple[str, ...]
    reward: bool


def independent_components(
    graph: DynamicsGraph, *, include_reward: bool = True
) -> tuple[Component, ...]:
    """Connected components of the two-slice graph (union-find over its edges).

    With ``include_reward=False`` the reward node is left out of the graph -- appropriate only when
    the reward is recomputed from the swapped transition rather than carried along.
    """
    nodes = [*graph.inputs, *graph.outputs]
    parent = {v: v for v in nodes}

    def find(v: str) -> str:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for src, dst in graph.edges():
        if dst == REWARD and not include_reward:
            continue
        parent[find(src)] = find(dst)

    groups: dict[str, list[str]] = {}
    for v in nodes:
        if v == REWARD and not include_reward:
            continue
        groups.setdefault(find(v), []).append(v)

    out: list[Component] = []
    for members in groups.values():
        mset = set(members)
        out.append(
            Component(
                states=tuple(s for s in graph.state_names if s in mset),
                next_states=tuple(s for s in graph.state_names if next_name(s) in mset),
                actions=tuple(a for a in graph.action_names if a in mset),
                reward=REWARD in mset,
            )
        )
    return tuple(out)


def coda_augment(
    data: FactoredTransitions,
    graph: DynamicsGraph,
    n: int,
    *,
    reward_fn: RewardFn | None = None,
    seed: int | None = None,
) -> FactoredTransitions:
    """``n`` new transitions, each a logged transition with one component swapped in from another.

    Terminal rows (``done``) are not used as sources -- whether an episode ends is not a node of the
    graph, so it cannot be assigned to a component -- and every output row has ``done=False``.
    ``reward_fn(states, actions, next_states) -> rewards`` recomputes the reward (see the module
    docstring); without it the reward travels with its own component.

    Raises ``ValueError`` when the graph has a single component: there is nothing independent to
    swap, and returning copies of the data would look like augmentation without being any.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if graph.state_names != data.state_names or graph.action_names != data.action_names:
        raise ValueError("graph and data name different state/action coordinates")
    comps = [
        c
        for c in independent_components(graph, include_reward=reward_fn is None)
        if c.states or c.next_states or c.actions or c.reward
    ]
    if len(comps) < 2:
        raise ValueError(
            "the dynamics graph is a single connected component: no sub-process is independent of "
            "the rest, so no swap is valid. CoDA needs factored dynamics."
        )
    live = np.flatnonzero(~data.dones)
    if live.size < 2:
        raise ValueError("need at least two non-terminal transitions to swap between")

    rng = np.random.default_rng(seed)
    base = rng.choice(live, size=n)
    donor = rng.choice(live, size=n)
    which = rng.integers(len(comps), size=n)

    s_index = {s: i for i, s in enumerate(data.state_names)}
    states = data.states[base].copy()
    next_states = data.next_states[base].copy()
    actions = data.actions[base].copy()
    rewards = data.rewards[base].copy()
    for k, comp in enumerate(comps):
        rows = np.flatnonzero(which == k)
        if rows.size == 0:
            continue
        src = donor[rows]
        si = np.asarray([s_index[s] for s in comp.states], dtype=np.int64)
        ni = np.asarray([s_index[s] for s in comp.next_states], dtype=np.int64)
        if si.size:
            states[np.ix_(rows, si)] = data.states[np.ix_(src, si)]
        if ni.size:
            next_states[np.ix_(rows, ni)] = data.next_states[np.ix_(src, ni)]
        if comp.actions:
            if data.discrete:
                actions[rows] = data.actions[src]
            else:
                ai = np.asarray([data.action_names.index(a) for a in comp.actions], dtype=np.int64)
                actions[np.ix_(rows, ai)] = data.actions[np.ix_(src, ai)]
        if comp.reward:
            rewards[rows] = data.rewards[src]
    if reward_fn is not None:
        rewards = np.asarray(reward_fn(states, actions, next_states), dtype=np.float64).reshape(-1)
    return FactoredTransitions(
        states=states,
        actions=actions,
        rewards=rewards,
        next_states=next_states,
        dones=np.zeros(n, dtype=bool),
        state_names=data.state_names,
        action_names=data.action_names,
        n_actions=data.n_actions,
    )

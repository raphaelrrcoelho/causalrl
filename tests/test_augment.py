"""causalrl.augment: CoDA swaps, counterfactual-action replay, and the buffer adapters."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from causalrl.augment import (
    LowFidelityError,
    action_dependent_outputs,
    add_to_replay_buffer,
    coda_augment,
    counterfactual_actions,
    independent_components,
    to_arrays,
)
from causalrl.augment.counterfactual import counterfactual_outcomes
from causalrl.dynamics import (
    DynamicsGraph,
    FactoredTransitions,
    collect_transitions,
    fit_dynamics_model,
)
from causalrl.envs.suite.factored import DistractorReachEnv

# Two independent sub-processes plus a reward that reads only the first:
#   p' = 0.8 p + [a == 1] + e_p,   q' = 0.5 q + e_q,   r = p + e_r
GRAPH = DynamicsGraph.from_parents(
    ("p", "q"), ("a",), {"p": ["p", "a"], "q": ["q"], "reward": ["p"]}
)


def _world(n: int, seed: int) -> FactoredTransitions:
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(n, 2))
    a = rng.integers(2, size=n)
    nxt = np.column_stack(
        [
            0.8 * s[:, 0] + (a == 1) + 0.1 * rng.normal(size=n),
            0.5 * s[:, 1] + 0.1 * rng.normal(size=n),
        ]
    )
    r = s[:, 0] + 0.1 * rng.normal(size=n)
    return FactoredTransitions(s, a, r, nxt, state_names=("p", "q"), n_actions=2)


def _true_noise(t: FactoredTransitions) -> np.ndarray:
    a = np.asarray(t.actions)
    return np.column_stack(
        [
            t.next_states[:, 0] - (0.8 * t.states[:, 0] + (a == 1)),
            t.next_states[:, 1] - 0.5 * t.states[:, 1],
            t.rewards - t.states[:, 0],
        ]
    )


# ---------------------------------------------------------------------------- CoDA


def test_components_follow_the_graph() -> None:
    comps = independent_components(GRAPH)
    assert len(comps) == 2
    p_comp = next(c for c in comps if "p" in c.states)
    q_comp = next(c for c in comps if "q" in c.states)
    assert p_comp.next_states == ("p",) and p_comp.actions == ("a",) and p_comp.reward
    assert q_comp.next_states == ("q",) and not q_comp.actions and not q_comp.reward
    # without the reward node, a reward reading both p and q no longer joins them
    joined = DynamicsGraph.from_parents(("p", "q"), ("a",), {"p": ["p"], "reward": ["p", "q"]})
    # {p, p', q, reward}, {a} (reaches nothing) and {q'} (no parents)
    assert len(independent_components(joined)) == 3
    assert len(independent_components(joined, include_reward=False)) == 4


def test_every_swapped_transition_satisfies_the_true_mechanisms() -> None:
    # The decisive property: a swap only recombines (input, output) pairs that generated each
    # other, so every augmented row's true structural noise is one some logged row already had.
    data = _world(400, seed=0)
    aug = coda_augment(data, GRAPH, 2000, seed=1)
    logged = _true_noise(data)
    new = _true_noise(aug)
    for j in range(3):
        known = np.round(logged[:, j], 10)
        assert np.isin(np.round(new[:, j], 10), known).all()
    # ... and the swap actually produced states that were never logged
    seen = {tuple(np.round(r, 10)) for r in data.states}
    assert sum(tuple(np.round(r, 10)) not in seen for r in aug.states) > 1000


def test_a_missing_edge_makes_coda_pair_outputs_with_inputs_that_did_not_cause_them() -> None:
    # Drop q -> q': q' becomes its own component and is swapped away from the q that produced it.
    wrong = DynamicsGraph.from_parents(("p", "q"), ("a",), {"p": ["p", "a"], "reward": ["p"]})
    data = _world(400, seed=0)
    aug = coda_augment(data, wrong, 2000, seed=1)
    known = np.round(_true_noise(data)[:, 1], 10)
    assert not np.isin(np.round(_true_noise(aug)[:, 1], 10), known).all()


def test_reward_fn_frees_the_swap_and_relabels() -> None:
    joined = DynamicsGraph.from_parents(
        ("p", "q"), ("a",), {"p": ["p", "a"], "q": ["q"], "reward": ["p", "q"]}
    )
    data = _world(200, seed=2)
    with pytest.raises(ValueError, match="single connected component"):
        coda_augment(data, joined, 10)
    aug = coda_augment(data, joined, 50, seed=0, reward_fn=lambda s, a, s2: s[:, 0] + s[:, 1])
    np.testing.assert_allclose(aug.rewards, aug.states[:, 0] + aug.states[:, 1])
    assert not aug.dones.any()


def test_coda_skips_terminal_rows_and_validates() -> None:
    data = _world(50, seed=3)
    dones = np.zeros(50, dtype=bool)
    dones[:48] = True
    marked = FactoredTransitions(
        data.states,
        data.actions,
        data.rewards,
        data.next_states,
        dones,
        state_names=data.state_names,
        n_actions=2,
    )
    aug = coda_augment(marked, GRAPH, 100, seed=0)
    for j in range(2):  # only the two live rows ever contribute a coordinate
        assert np.isin(aug.states[:, j], data.states[48:, j]).all()
    with pytest.raises(ValueError, match="n must be positive"):
        coda_augment(data, GRAPH, 0)
    dones[:] = True
    all_done = FactoredTransitions(
        data.states,
        data.actions,
        data.rewards,
        data.next_states,
        dones,
        state_names=data.state_names,
        n_actions=2,
    )
    with pytest.raises(ValueError, match="non-terminal"):
        coda_augment(all_done, GRAPH, 5)


# ---------------------------------------------------------------------------- counterfactual


def test_counterfactual_actions_cover_every_other_action() -> None:
    data = _world(1000, seed=4)
    model = fit_dynamics_model(data, GRAPH)
    assert action_dependent_outputs(model) == ("p'",)
    aug = counterfactual_actions(data, model, include_factual=True)
    assert len(aug) == 2 * len(data)
    flipped = aug.subset(np.arange(len(data), 2 * len(data)))
    np.testing.assert_array_equal(np.asarray(flipped.actions), 1 - np.asarray(data.actions))
    # p' moves by exactly the action effect (1.0) -- recovered up to estimation error ...
    delta = flipped.next_states[:, 0] - data.next_states[:, 0]
    expected = np.where(np.asarray(data.actions) == 1, -1.0, 1.0)
    assert np.max(np.abs(delta - expected)) < 0.05
    # ... and q' and the reward, which the action does not reach, are replayed exactly.
    np.testing.assert_allclose(flipped.next_states[:, 1], data.next_states[:, 1], atol=1e-10)
    np.testing.assert_allclose(flipped.rewards, data.rewards, atol=1e-10)
    outs = counterfactual_outcomes(data, model, 1 - np.asarray(data.actions))
    np.testing.assert_allclose(outs["p'"], flipped.next_states[:, 0])


def test_fidelity_gate_refuses_a_poorly_fit_action_mechanism() -> None:
    rng = np.random.default_rng(5)
    data = _world(300, seed=5)
    noisy = FactoredTransitions(
        data.states,
        data.actions,
        data.rewards,
        data.next_states + np.column_stack([5.0 * rng.normal(size=300), np.zeros(300)]),
        state_names=data.state_names,
        n_actions=2,
    )
    model = fit_dynamics_model(noisy, GRAPH)
    with pytest.raises(LowFidelityError, match="p'"):
        counterfactual_actions(noisy, model)
    assert len(counterfactual_actions(noisy, model, min_r2=None)) == 300


def test_the_fidelity_gate_cannot_see_a_missing_action_edge() -> None:
    # The documented limitation, pinned: with a -> x' forbidden the x' mechanism still fits well
    # (the action's share of its variance is small), so the gate passes -- and every counterfactual
    # claims the action leaves x unchanged.
    env = DistractorReachEnv(seed=0)
    data = collect_transitions(env, 1500, seed=0, state_names=env.state_names)
    truth = env.true_graph()
    wrong = DynamicsGraph.from_parents(
        truth.state_names,
        truth.action_names,
        {k: sorted(v - ({"a"} if k == "x'" else set())) for k, v in truth.parents.items()},
    )
    model = fit_dynamics_model(data, wrong)
    assert model.fidelity["x'"] > 0.9  # the gate is satisfied
    aug = counterfactual_actions(data, model)
    np.testing.assert_allclose(aug.next_states[: len(data), 0], data.next_states[:, 0], atol=1e-10)


def test_continuous_counterfactuals_sample_inside_the_logged_range() -> None:
    rng = np.random.default_rng(6)
    s = rng.normal(size=(800, 1))
    a = rng.uniform(-1, 1, size=(800, 1))
    nxt = 0.5 * s + 2.0 * a + 0.05 * rng.normal(size=(800, 1))
    data = FactoredTransitions(s, a, -np.abs(s[:, 0]), nxt)
    graph = DynamicsGraph.from_parents(("s0",), ("a0",), {"s0": ["s0", "a0"], "reward": ["s0"]})
    model = fit_dynamics_model(data, graph)
    aug = counterfactual_actions(data, model, n_samples=3, seed=0)
    assert len(aug) == 2400
    acts = np.asarray(aug.actions)
    assert acts.min() >= a.min() and acts.max() <= a.max()
    noise = data.next_states[:, 0] - (0.5 * s[:, 0] + 2.0 * a[:, 0])
    implied = aug.next_states[:, 0] - (0.5 * aug.states[:, 0] + 2.0 * acts[:, 0])
    assert np.max(np.abs(implied - np.tile(noise, 3))) < 0.05
    with pytest.raises(ValueError, match="n_samples"):
        counterfactual_actions(data, model, n_samples=0)


def test_counterfactual_refuses_when_the_action_reaches_nothing() -> None:
    graph = DynamicsGraph.from_parents(("p", "q"), ("a",), {"p": ["p"], "q": ["q"]})
    data = _world(100, seed=7)
    with pytest.raises(ValueError, match="nothing to augment"):
        counterfactual_actions(data, fit_dynamics_model(data, graph))


# ---------------------------------------------------------------------------- adapters


class _FakeBuffer:
    n_envs = 1

    def __init__(self) -> None:
        self.rows: list[tuple[Any, ...]] = []

    def add(self, obs: Any, next_obs: Any, action: Any, reward: Any, done: Any, infos: Any) -> None:
        self.rows.append((obs, next_obs, action, reward, done, infos))


def test_replay_buffer_adapter_writes_single_env_steps() -> None:
    data = _world(5, seed=8)
    buf = _FakeBuffer()
    assert add_to_replay_buffer(buf, data) == 5
    obs, nxt, action, reward, done, infos = buf.rows[2]
    assert obs.shape == (1, 2) and obs.dtype == np.float32 and nxt.shape == (1, 2)
    assert action.shape == (1,) and int(action[0]) == int(np.asarray(data.actions)[2])
    assert reward.shape == (1,) and done.shape == (1,) and infos == [{}]
    buf.n_envs = 4
    with pytest.raises(ValueError, match="n_envs"):
        add_to_replay_buffer(buf, data)


def test_to_arrays_names_columns_like_offline_rl() -> None:
    arrays = to_arrays(_world(7, seed=9))
    assert set(arrays) == {"observations", "actions", "rewards", "next_observations", "terminals"}
    assert arrays["observations"].dtype == np.float32 and arrays["observations"].shape == (7, 2)

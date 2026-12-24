"""causalrl.dynamics: transitions, edge tests, the learned dynamics graph, the state partition, the
abstraction wrapper and the additive-noise model."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest

from causalrl.discovery.ci_continuous import chi2_sf, gcm_test, partial_f_test
from causalrl.dynamics import (
    REWARD,
    CausalStateAbstraction,
    DynamicsGraph,
    FactoredTransitions,
    collect_transitions,
    fit_dynamics_model,
    learn_dynamics_graph,
    partition_state,
)
from causalrl.envs.suite.factored import DistractorReachEnv


@pytest.fixture(scope="module")
def env() -> DistractorReachEnv:
    return DistractorReachEnv(seed=0)


@pytest.fixture(scope="module")
def logged(env: DistractorReachEnv) -> FactoredTransitions:
    return collect_transitions(env, 2000, seed=0, state_names=env.state_names)


# ---------------------------------------------------------------------------- transitions


def test_transitions_validate_shapes_and_names() -> None:
    s = np.zeros((5, 2))
    ok = FactoredTransitions(s, np.zeros(5, dtype=int), np.zeros(5), s)
    assert ok.discrete and ok.n_actions == 1 and ok.state_names == ("s0", "s1")
    with pytest.raises(ValueError, match="matching"):
        FactoredTransitions(s, np.zeros(5, dtype=int), np.zeros(5), np.zeros((5, 3)))
    with pytest.raises(ValueError, match="reserved"):
        FactoredTransitions(s, np.zeros(5, dtype=int), np.zeros(5), s, state_names=("reward", "b"))
    with pytest.raises(ValueError, match="one node"):
        FactoredTransitions(s, np.zeros(5, dtype=int), np.zeros(5), s, action_names=("a", "b"))
    with pytest.raises(ValueError, match="outside n_actions"):
        FactoredTransitions(s, np.full(5, 3), np.zeros(5), s, n_actions=2)
    cont = FactoredTransitions(s, np.zeros((5, 2)), np.zeros(5), s)
    assert not cont.discrete and cont.action_names == ("a0", "a1")


def test_concat_and_subset_round_trip(logged: FactoredTransitions) -> None:
    head = logged.subset(np.arange(10))
    both = head.concat(logged.subset(np.arange(10, 30)))
    assert len(both) == 30
    np.testing.assert_array_equal(both.states, logged.states[:30])
    np.testing.assert_array_equal(both.actions, logged.actions[:30])


def test_collect_transitions_continuous_action_space() -> None:
    class Drift(gym.Env[np.ndarray, np.ndarray]):
        observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(1,))
        action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,))

        def reset(self, *, seed=None, options=None):  # type: ignore[no-untyped-def]
            super().reset(seed=seed)
            self.x = np.zeros(1)
            return self.x.copy(), {}

        def step(self, action):  # type: ignore[no-untyped-def]
            self.x = 0.5 * self.x + np.asarray(action) + 0.1 * self.np_random.normal(size=1)
            return self.x.copy(), float(-abs(self.x[0])), False, False, {}

    data = collect_transitions(Drift(), 600, seed=1)
    assert not data.discrete and data.actions.shape == (600, 1)
    g = learn_dynamics_graph(data, test="linear")
    assert g.parents_of("s0") == {"s0", "a0"}


# ---------------------------------------------------------------------------- edge tests


def test_chi2_tail_matches_known_quantiles() -> None:
    assert chi2_sf(3.841, 1) == pytest.approx(0.05, abs=1e-3)
    assert chi2_sf(11.07, 5) == pytest.approx(0.05, abs=3e-3)
    assert chi2_sf(0.0, 3) == 1.0


def test_quadratic_test_sees_curvature_the_linear_test_misses() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1500, 1))
    rest = rng.normal(size=(1500, 2))
    y = x[:, 0] ** 2 + 0.1 * rng.normal(size=1500)  # symmetric: no linear trace at all
    assert partial_f_test(x, rest, y, degree=1).p_value > 1e-3
    assert partial_f_test(x, rest, y, degree=2).p_value < 1e-10


def test_quadratic_test_does_not_turn_misfit_into_a_false_edge() -> None:
    # z is a nonlinear function of x and carries nothing about y beyond x. A linear reduced model
    # leaves x**2 in the residual, which z then "explains"; the second-order one absorbs it.
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2000, 1))
    z = x**2 + 0.1 * rng.normal(size=(2000, 1))
    y = x[:, 0] ** 2 + 0.1 * rng.normal(size=2000)
    assert partial_f_test(z, x, y, degree=1).p_value < 1e-6  # the false edge
    assert partial_f_test(z, x, y, degree=2).p_value > 0.01


def test_gcm_separates_a_nonlinear_null_from_a_real_edge() -> None:
    rng = np.random.default_rng(2)
    x = rng.uniform(-2, 2, size=(1500, 1))
    noise = rng.normal(size=(1500, 1))
    z = np.sin(3 * x) + 0.3 * noise
    y_null = np.sin(3 * x[:, 0]) + 0.1 * rng.normal(size=1500)
    y_edge = y_null + 0.5 * noise[:, 0]
    assert gcm_test(z, x, y_null).p_value > 0.01
    assert gcm_test(z, x, y_edge).p_value < 1e-6


def test_partial_f_test_rejects_unknown_degree() -> None:
    with pytest.raises(ValueError, match="degree"):
        partial_f_test(np.zeros((5, 1)), np.zeros((5, 1)), np.zeros(5), degree=3)


# ---------------------------------------------------------------------------- the graph


def test_learns_the_true_graph_of_the_distractor_env(
    env: DistractorReachEnv, logged: FactoredTransitions
) -> None:
    learned = learn_dynamics_graph(logged)
    assert learned.parents == env.true_graph().parents
    assert learned.method == "quadratic" and learned.n == 2000
    assert len(learned.tests) == len(learned.outputs) * len(learned.inputs)


def test_linear_test_is_fooled_by_the_curved_reward(logged: FactoredTransitions) -> None:
    # reward = -(x - 1)**2: the linear test's misfit leaks into false reward edges at this n on at
    # least one seed, which is exactly why "quadratic" is the default. The misfit drifts with x, so
    # the default noise check sees it as serial correlation: that keeps the false edges out, and
    # naming the reward in `dependent_noise` is the cue to try a more flexible test.
    logs = [collect_transitions(DistractorReachEnv(seed=s), 4000, seed=s) for s in range(3)]
    plain = [learn_dynamics_graph(log, test="linear", noise="independent") for log in logs]
    assert any(g.parents[REWARD] != {"s0"} for g in plain)
    checked = [learn_dynamics_graph(log, test="linear") for log in logs]
    assert all(g.parents[REWARD] == {"s0"} and REWARD in g.dependent_noise for g in checked)


def test_known_and_forbidden_override_the_tests(logged: FactoredTransitions) -> None:
    g = learn_dynamics_graph(logged, known={"d0": ["wind"]}, forbidden=[("a", "x")])
    assert "wind" in g.parents_of("d0")  # pinned though false
    assert "a" not in g.parents_of("x")  # forbidden though true
    assert all((t.source, t.target) != ("a", "x'") for t in g.tests)


def test_bonferroni_is_the_default_and_none_is_looser(logged: FactoredTransitions) -> None:
    strict = learn_dynamics_graph(logged, test="linear")
    loose = learn_dynamics_graph(logged, test="linear", correction="none")
    assert strict.alpha is not None and loose.alpha == 0.05
    assert strict.alpha == pytest.approx(0.05 / len(strict.tests))
    assert set(strict.edges()) <= set(loose.edges())


def test_learn_rejects_bad_arguments(logged: FactoredTransitions) -> None:
    with pytest.raises(ValueError, match="unknown test"):
        learn_dynamics_graph(logged, test="pc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="too few"):
        learn_dynamics_graph(logged.subset(np.arange(5)))
    with pytest.raises(ValueError, match="alpha"):
        learn_dynamics_graph(logged, alpha=1.5)


def test_graph_construction_and_views() -> None:
    g = DynamicsGraph.from_parents(("p", "q"), ("a",), {"p": ["p", "a"], "reward": ["p"]})
    assert g.parents_of("q") == frozenset()
    assert g.edges() == [("a", "p'"), ("p", "p'"), ("p", "reward")]
    cg = g.to_causal_graph()
    assert set(cg.parents("reward")) == {"p"}
    assert "p' <- a, p" in g.summary()
    with pytest.raises(ValueError, match="unknown output"):
        DynamicsGraph.from_parents(("p",), ("a",), {"zz": ["p"]})
    with pytest.raises(ValueError, match="unknown inputs"):
        DynamicsGraph.from_parents(("p",), ("a",), {"p": ["nope"]})


# ---------------------------------------------------------------------------- partition


def test_partition_sorts_every_kind_of_coordinate(env: DistractorReachEnv) -> None:
    part = partition_state(env.true_graph())
    assert part.controllable_relevant == ("x",)
    assert part.uncontrollable_relevant == ("wind",)
    assert part.controllable_irrelevant == ("lamp", "shadow")
    assert part.irrelevant == ("d0", "d1", "d2")
    assert part.sufficient == ("x", "wind") and part.indices == (0, 1)
    assert "keep 2 of 7" in str(part)


def test_relevance_is_closed_backwards_through_time() -> None:
    # reward reads only c; c' reads b; b' reads a-the-state. All three matter, though only c is a
    # direct reward parent -- a one-step reading would drop b and s.
    g = DynamicsGraph.from_parents(
        ("s", "b", "c", "n"),
        ("a",),
        {"s": ["s", "a"], "b": ["s"], "c": ["b"], "n": ["n"], "reward": ["c"]},
    )
    part = partition_state(g)
    assert part.sufficient == ("s", "b", "c")
    assert part.controllable_relevant == ("s", "b", "c")
    assert part.irrelevant == ("n",)


# ---------------------------------------------------------------------------- abstraction


def test_abstraction_wrapper_projects_observations(env: DistractorReachEnv) -> None:
    wrapped = CausalStateAbstraction.from_graph(DistractorReachEnv(seed=3), env.true_graph())
    raw = DistractorReachEnv(seed=3)
    obs_w, _ = wrapped.reset(seed=5)
    obs_r, _ = raw.reset(seed=5)
    assert wrapped.observation_space.shape == (2,)
    np.testing.assert_array_equal(obs_w, obs_r[[0, 1]])
    step_w = wrapped.step(2)[0]
    step_r = raw.step(2)[0]
    np.testing.assert_array_equal(step_w, step_r[[0, 1]])


def test_abstraction_wrapper_refuses_what_it_cannot_represent() -> None:
    with pytest.raises(TypeError, match="Box"):
        CausalStateAbstraction(gym.make("FrozenLake-v1"), [0])
    with pytest.raises(ValueError, match="nothing to keep"):
        CausalStateAbstraction(DistractorReachEnv(), [])
    with pytest.raises(ValueError, match="out of range"):
        CausalStateAbstraction(DistractorReachEnv(), [99])


# ---------------------------------------------------------------------------- the model


def _linear_world(n: int, seed: int) -> tuple[FactoredTransitions, np.ndarray, np.ndarray]:
    """s' = A s + B[a] + e with a known A, B; reward = s_0 + 2 [a == 1] + e_r."""
    rng = np.random.default_rng(seed)
    a_mat = np.array([[0.8, 0.0, 0.0], [0.3, 0.5, 0.0], [0.0, 0.0, 0.9]])
    b_mat = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])  # row per action
    s = rng.normal(size=(n, 3))
    act = rng.integers(3, size=n)
    nxt = s @ a_mat.T + b_mat[act] + 0.2 * rng.normal(size=(n, 3))
    rew = s[:, 0] + 2.0 * (act == 1) + 0.1 * rng.normal(size=n)
    return FactoredTransitions(s, act, rew, nxt, n_actions=3), a_mat, b_mat


def test_counterfactual_matches_the_true_structural_counterfactual() -> None:
    data, a_mat, b_mat = _linear_world(3000, seed=0)
    graph = learn_dynamics_graph(data)
    model = fit_dynamics_model(data, graph)
    alt = (np.asarray(data.actions) + 1) % 3
    cf = model.counterfactual(data, alt)
    true_noise = data.next_states - (data.states @ a_mat.T + b_mat[np.asarray(data.actions)])
    truth = data.states @ a_mat.T + b_mat[alt] + true_noise
    assert np.max(np.abs(cf.next_states - truth)) < 0.05
    true_r = data.rewards + 2.0 * ((alt == 1).astype(float) - (np.asarray(data.actions) == 1))
    assert np.max(np.abs(cf.rewards - true_r)) < 0.05
    # outputs with no action parent are replayed exactly, whatever the fit
    np.testing.assert_allclose(cf.next_states[:, 1:], data.next_states[:, 1:], atol=1e-10)


def test_fidelity_reports_held_out_fit_and_nan_without_parents() -> None:
    data, _, _ = _linear_world(2000, seed=1)
    graph = DynamicsGraph.from_parents(
        data.state_names,
        data.action_names,
        {"s0": ["s0", "a"], "s1": ["s0", "s1"], "s2": [], "reward": ["s0", "a"]},
    )
    model = fit_dynamics_model(data, graph)
    assert model.fidelity["s0'"] > 0.9
    assert math.isnan(model.fidelity["s2'"])  # nothing to explain with no parents
    # s1' has the right parents but more noise relative to its signal; s2' (no parents) never counts
    assert model.poorly_fit(0.95) == ("s1'",)
    assert model.poorly_fit(0.5) == ()
    mean_next, mean_r = model.predict(data.states[:3], np.array([0, 1, 2]))
    assert mean_next.shape == (3, 3) and mean_r.shape == (3,)
    draw_next, draw_r = model.sample(
        data.states[:4], np.zeros(4, dtype=int), np.random.default_rng(0)
    )
    assert draw_next.shape == (4, 3) and draw_r.shape == (4,)


def test_rff_features_fit_a_nonlinear_mechanism_better() -> None:
    rng = np.random.default_rng(3)
    s = rng.uniform(-2, 2, size=(2000, 1))
    act = rng.integers(2, size=2000)
    nxt = np.sin(2 * s) + 0.5 * act[:, None] + 0.05 * rng.normal(size=(2000, 1))
    data = FactoredTransitions(s, act, np.zeros(2000), nxt, n_actions=2)
    graph = DynamicsGraph.from_parents(("s0",), ("a",), {"s0": ["s0", "a"]})
    lin = fit_dynamics_model(data, graph, features="linear")
    rff = fit_dynamics_model(data, graph, features="rff")
    assert rff.fidelity["s0'"] > lin.fidelity["s0'"] + 0.1
    with pytest.raises(ValueError, match="unknown features"):
        fit_dynamics_model(data, graph, features="poly")  # type: ignore[arg-type]


def test_model_rejects_a_graph_over_other_coordinates(logged: FactoredTransitions) -> None:
    other = DynamicsGraph.from_parents(("p",), ("a",), {})
    with pytest.raises(ValueError, match="different"):
        fit_dynamics_model(logged, other)

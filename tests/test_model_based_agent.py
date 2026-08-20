"""Planning inside a fitted SCM (plan: sub-project 4, plan-in-model)."""

from __future__ import annotations

import numpy as np
import pytest

from causalrl.agents.model_based import ModelBasedAgent
from causalrl.envs.suite.simpson_bandit import SimpsonBandit
from causalrl.scm.graph import CausalGraph


def _simpson_data(n: int = 20_000, seed: int = 0) -> dict[str, np.ndarray]:
    return SimpsonBandit(seed=seed).sample(n, seed=seed)


def test_one_step_planning_recovers_the_interventional_optimum() -> None:
    # SimpsonBandit: E[Y|do(A=1)] = 0.50 > E[Y|do(A=0)] = 0.40, while the naive marginal reverses.
    env = SimpsonBandit(seed=0)
    agent = ModelBasedAgent(n_actions=2, graph=env.graph, treatment="A", outcome="Y", seed=0)
    agent.fit(_simpson_data())

    assert agent.act({"Z": 0}) in (0, 1)
    assert int(np.argmax(agent.values)) == 1
    assert agent.values[1] == pytest.approx(0.50, abs=0.05)
    assert agent.values[0] == pytest.approx(0.40, abs=0.05)


def test_fit_records_provenance_and_report() -> None:
    env = SimpsonBandit(seed=0)
    agent = ModelBasedAgent(n_actions=2, graph=env.graph, seed=0).fit(_simpson_data())

    assert agent.scm is not None
    assert agent.scm.provenance == "fitted"
    assert agent.fit_report is not None
    assert {node.node for node in agent.fit_report.nodes} == {"Z", "A", "Y"}


def test_act_before_fit_raises() -> None:
    env = SimpsonBandit(seed=0)
    agent = ModelBasedAgent(n_actions=2, graph=env.graph)
    with pytest.raises(RuntimeError, match="fit"):
        agent.act({"Z": 0})


def test_multi_step_requires_state_and_next_state() -> None:
    env = SimpsonBandit(seed=0)
    with pytest.raises(ValueError, match=r"state.*next_state"):
        ModelBasedAgent(n_actions=2, graph=env.graph, plan_horizon=3)


def test_plan_horizon_below_one_is_rejected() -> None:
    env = SimpsonBandit(seed=0)
    with pytest.raises(ValueError, match="plan_horizon"):
        ModelBasedAgent(n_actions=2, graph=env.graph, plan_horizon=0)


def _delayed_reward_data(n: int = 20_000, seed: int = 0) -> dict[str, np.ndarray]:
    """Investment world: A=1 costs now (-0.1 at S=0) and pays 1.0 per step once S=1.

    S_next = A, so a myopic planner at S=0 prefers A=0 (0.0 > -0.1) and never reaches the paying
    state; a planner that looks two steps ahead takes the cost.
    """
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    y = np.where((s == 1) & (a == 1), 1.0, np.where((s == 0) & (a == 1), -0.1, 0.0))
    return {
        "S": s.astype(float),
        "A": a,
        "S_next": a.astype(float),
        "Y": y + rng.normal(0.0, 0.01, size=n),
    }


def _delayed_reward_graph() -> CausalGraph:
    return CausalGraph(directed_edges=[("S", "S_next"), ("A", "S_next"), ("S", "Y"), ("A", "Y")])


def _delayed_agent(plan_horizon: int) -> ModelBasedAgent:
    return ModelBasedAgent(
        n_actions=2,
        graph=_delayed_reward_graph(),
        treatment="A",
        outcome="Y",
        plan_horizon=plan_horizon,
        state=["S"],
        next_state=["S_next"],
        n_rollouts=256,
        seed=0,
    ).fit(_delayed_reward_data())


def test_lookahead_takes_the_investment_that_myopia_refuses() -> None:
    assert _delayed_agent(plan_horizon=1).act({"S": 0.0}) == 0
    assert _delayed_agent(plan_horizon=3).act({"S": 0.0}) == 1


def test_horizon_one_mpc_matches_the_one_step_values() -> None:
    # The design's central correctness claim: MPC at horizon 1 IS argmax E[Y|do(a)].
    agent = _delayed_agent(plan_horizon=1)
    agent.act({"S": 0.0})
    myopic = list(agent.values)
    assert myopic[0] == pytest.approx(0.0, abs=0.02)
    assert myopic[1] == pytest.approx(-0.1, abs=0.02)


def test_shooting_agrees_with_enumeration() -> None:
    enumerated = _delayed_agent(plan_horizon=3)
    enumerated.candidates = 10_000  # 2**3 = 8 <= candidates -> exhaustive
    sampled = _delayed_agent(plan_horizon=3)
    sampled.candidates = 4  # forces random shooting
    assert enumerated.act({"S": 0.0}) == sampled.act({"S": 0.0})


def test_state_and_next_state_must_be_given_together() -> None:
    # Regression: __init__ used to gate this only at plan_horizon > 1, so state=given,
    # next_state=None, plan_horizon=1 silently built an agent that died later inside
    # transition_from_scm instead of failing fast at construction.
    env = SimpsonBandit(seed=0)
    with pytest.raises(ValueError, match=r"state.*next_state"):
        ModelBasedAgent(n_actions=2, graph=env.graph, state=("Z",))
    with pytest.raises(ValueError, match=r"state.*next_state"):
        ModelBasedAgent(n_actions=2, graph=env.graph, next_state=("Y",))


def _binary_reward_data(n: int = 20_000, seed: int = 0) -> dict[str, np.ndarray]:
    """Same S/A/S_next dynamics as the investment world, but Y is integer-valued (binary).

    Exercises the reward noise contract: fit_scm routes an integer-valued column to TabularCPT
    (not ANMFit), whose ``noise`` argument is a Uniform(0,1) quantile, not additive noise.
    """
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    y = ((s == 1) & (a == 1)).astype(float)
    return {
        "S": s.astype(float),
        "A": a,
        "S_next": a.astype(float),
        "Y": y,
    }


def _binary_reward_agent(plan_horizon: int) -> ModelBasedAgent:
    return ModelBasedAgent(
        n_actions=2,
        graph=_delayed_reward_graph(),
        treatment="A",
        outcome="Y",
        plan_horizon=plan_horizon,
        state=["S"],
        next_state=["S_next"],
        n_rollouts=256,
        seed=0,
    ).fit(_binary_reward_data())


def test_discrete_reward_is_not_forced_to_its_smallest_level() -> None:
    # Y = 1{S=1, A=1} is integer-valued -> fit_scm routes it to TabularCPT, whose `noise`
    # argument is a Uniform(0,1) quantile rather than additive noise. From S=0, only the plan
    # that invests then cashes in reaches Y=1; reading the reward as "always the smallest
    # observed level" (the bug) would silently return 0.0 for every sequence and never tell
    # them apart.
    agent = _binary_reward_agent(plan_horizon=2)
    assert agent.act({"S": 0.0}) == 1
    assert agent.values[0] == pytest.approx(0.0, abs=0.05)
    assert agent.values[1] == pytest.approx(1.0, abs=0.05)


def _extra_parent_graph() -> CausalGraph:
    return CausalGraph(
        directed_edges=[("S", "S_next"), ("A", "S_next"), ("S", "Y"), ("A", "Y"), ("Z", "Y")]
    )


def _extra_parent_data(n: int = 2000, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    z = rng.integers(0, 2, size=n)
    y = s + a + z + rng.normal(0.0, 0.1, size=n)
    return {
        "S": s.astype(float),
        "A": a,
        "Z": z.astype(float),
        "S_next": a.astype(float),
        "Y": y,
    }


def test_outcome_with_extra_parent_is_refused() -> None:
    # Y also depends on confounder Z, which rollout planning does not roll forward -- act()
    # must refuse with a clear message naming Z rather than crash on a bare KeyError three
    # frames deep inside the fitted mechanism.
    agent = ModelBasedAgent(
        n_actions=2,
        graph=_extra_parent_graph(),
        treatment="A",
        outcome="Y",
        plan_horizon=2,
        state=["S"],
        next_state=["S_next"],
    ).fit(_extra_parent_data())
    with pytest.raises(ValueError, match="Z"):
        agent.act({"S": 0.0})


def test_candidate_sequences_always_covers_every_first_action() -> None:
    # At n_actions=5, candidates=5, pure random shooting would cover all 5 first actions only
    # ~3.8% of the time (5!/5**5); the missing-head patch guarantees it by construction, always.
    agent = ModelBasedAgent(
        n_actions=5,
        graph=_delayed_reward_graph(),
        treatment="A",
        outcome="Y",
        plan_horizon=3,
        state=["S"],
        next_state=["S_next"],
        candidates=5,
        seed=0,
    )
    sequences = agent._candidate_sequences()
    assert len(sequences) == agent.candidates
    assert {seq[0] for seq in sequences} == set(range(5))


def test_top_level_exports() -> None:
    import causalrl

    assert causalrl.ModelBasedAgent is ModelBasedAgent
    assert callable(causalrl.transition_from_scm)
    assert "ModelBasedAgent" in causalrl.__all__
    assert "transition_from_scm" in causalrl.__all__


def test_one_step_values_agree_with_the_backdoor_planner() -> None:
    from causalrl.agents.mbrl import BackdoorAdjustedAgent

    env = SimpsonBandit(seed=0)
    data = env.sample(40_000, seed=1)

    model_based = ModelBasedAgent(n_actions=2, graph=env.graph, n_rollouts=20_000, seed=0).fit(data)
    model_based.act({"Z": 0})

    backdoor = BackdoorAdjustedAgent(2, graph=env.graph)
    backdoor.fit(data)

    # Two routes to E[Y|do(A=a)]: adjustment on the table vs rollout in the fitted model.
    np.testing.assert_allclose(model_based.values, backdoor.values, atol=0.03)

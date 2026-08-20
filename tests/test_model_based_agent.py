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

"""Planning inside a fitted SCM (plan: sub-project 4, plan-in-model)."""

from __future__ import annotations

import numpy as np
import pytest

from causalrl.agents.model_based import ModelBasedAgent
from causalrl.envs.suite.simpson_bandit import SimpsonBandit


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


def test_act_refuses_multi_step_planning_for_now() -> None:
    env = SimpsonBandit(seed=0)
    agent = ModelBasedAgent(
        n_actions=2, graph=env.graph, plan_horizon=3, state=("Z",), next_state=("Y",)
    ).fit(_simpson_data())
    with pytest.raises(NotImplementedError, match="plan_horizon"):
        agent.act({"Z": 0})

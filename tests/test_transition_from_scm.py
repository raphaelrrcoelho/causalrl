"""The fitted-mechanism -> Transition bridge (plan: sub-project 4, plan-in-model)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.distributions import Normal

from causalrl.scm.fit import fit_scm
from causalrl.scm.graph import CausalGraph
from causalrl.scm.unrolled import build_unrolled_scm, transition_from_scm


def _linear_dynamics_data(n: int = 4000, seed: int = 0) -> dict[str, np.ndarray]:
    """S_next = 0.5*S + 2.0*A + noise, with A randomized so the fit is unconfounded."""
    rng = np.random.default_rng(seed)
    s = rng.normal(0.0, 1.0, size=n)
    a = rng.integers(0, 2, size=n)
    s_next = 0.5 * s + 2.0 * a + rng.normal(0.0, 0.1, size=n)
    return {"S": s, "A": a, "S_next": s_next}


def _fit() -> object:
    graph = CausalGraph(directed_edges=[("S", "S_next"), ("A", "S_next")])
    return fit_scm(_linear_dynamics_data(), graph=graph, seed=0)


def test_transition_reproduces_the_fitted_mechanism() -> None:
    scm = _fit()
    transition = transition_from_scm(scm, state=["S"], action="A", next_state=["S_next"])

    state_t = torch.tensor([[0.0], [1.0], [2.0]])
    noise = torch.zeros(3)
    out = transition(state_t, 1, {}, noise)

    assert out.shape == (3, 1)
    # 0.5*S + 2.0*1 at zero noise
    np.testing.assert_allclose(out[:, 0].numpy(), [2.0, 2.5, 3.0], atol=0.15)


def test_transition_responds_to_the_action() -> None:
    scm = _fit()
    transition = transition_from_scm(scm, state=["S"], action="A", next_state=["S_next"])

    state_t = torch.zeros((3, 1))
    noise = torch.zeros(3)
    at_zero = transition(state_t, 0, {}, noise)[:, 0]
    at_one = transition(state_t, 1, {}, noise)[:, 0]

    np.testing.assert_allclose((at_one - at_zero).numpy(), [2.0, 2.0, 2.0], atol=0.15)


def test_bridge_composes_with_build_unrolled_scm() -> None:
    scm = _fit()
    transition = transition_from_scm(scm, state=["S"], action="A", next_state=["S_next"])

    unrolled = build_unrolled_scm(
        transition,
        horizon=2,
        state0_dist=Normal(torch.zeros(1), torch.tensor([1e-6])),
        latents={},
        actions=[1, 1],
    )

    sample = unrolled.see(2000, seed=0)
    # From ~0: step 1 -> ~2.0, step 2 -> 0.5*2.0 + 2.0 = ~3.0
    assert sample["state_1"].mean().item() == pytest.approx(2.0, abs=0.15)
    assert sample["state_2"].mean().item() == pytest.approx(3.0, abs=0.2)


def test_multi_dimensional_state_is_refused() -> None:
    scm = _fit()
    with pytest.raises(NotImplementedError, match="scalar state"):
        transition_from_scm(scm, state=["S", "S2"], action="A", next_state=["S_next", "S2_next"])

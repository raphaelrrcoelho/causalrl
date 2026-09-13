"""Pure-numpy two-phase simplex (plan: CCE polytope bounds need an LP, core ships no scipy)."""

from __future__ import annotations

import numpy as np
import pytest

from causalrl.magames._lp import LPResult, solve_lp


def test_min_over_simplex_puts_mass_on_smallest_coefficient() -> None:
    res = solve_lp([3.0, 1.0, 2.0], a_eq=[[1.0, 1.0, 1.0]], b_eq=[1.0])
    assert res.status == "optimal"
    assert res.value == pytest.approx(1.0)
    assert res.x is not None
    np.testing.assert_allclose(res.x, [0.0, 1.0, 0.0], atol=1e-9)


def test_max_via_negated_objective() -> None:
    res = solve_lp([-3.0, -1.0, -2.0], a_eq=[[1.0, 1.0, 1.0]], b_eq=[1.0])
    assert res.status == "optimal"
    assert res.value is not None and -res.value == pytest.approx(3.0)


def test_two_binding_inequalities() -> None:
    # min -x1 - x2  s.t.  x1 + 2 x2 <= 4,  3 x1 + x2 <= 6  ->  x = (8/5, 6/5), value -14/5
    res = solve_lp([-1.0, -1.0], a_ub=[[1.0, 2.0], [3.0, 1.0]], b_ub=[4.0, 6.0])
    assert res.status == "optimal"
    assert res.value == pytest.approx(-14.0 / 5.0)
    assert res.x is not None
    np.testing.assert_allclose(res.x, [8.0 / 5.0, 6.0 / 5.0], atol=1e-8)


def test_infeasible_detected() -> None:
    res = solve_lp([1.0, 1.0], a_eq=[[1.0, 1.0]], b_eq=[-1.0])
    assert res == LPResult("infeasible", None, None)


def test_unbounded_detected() -> None:
    res = solve_lp([-1.0])
    assert res.status == "unbounded"


def test_degenerate_face_terminates() -> None:
    # The objective is constant on the optimal face; Bland's rule must still terminate.
    res = solve_lp([1.0, 1.0], a_eq=[[1.0, 1.0]], b_eq=[1.0])
    assert res.status == "optimal"
    assert res.value == pytest.approx(1.0)


def test_negative_rhs_row_is_flipped() -> None:
    # x1 >= 1 encoded as -x1 <= -1; minimum of x1 is 1.
    res = solve_lp([1.0], a_ub=[[-1.0]], b_ub=[-1.0])
    assert res.status == "optimal"
    assert res.value == pytest.approx(1.0)


def test_mixed_equality_and_inequality() -> None:
    # Probability vector with x1 capped at 0.25: max 3 x1 + 2 x3 fills the cap first,
    # then puts the rest on x3 -> x = (0.25, 0, 0.75), value 3(0.25) + 2(0.75) = 2.25.
    res = solve_lp(
        [-3.0, 0.0, -2.0],
        a_ub=[[1.0, 0.0, 0.0]],
        b_ub=[0.25],
        a_eq=[[1.0, 1.0, 1.0]],
        b_eq=[1.0],
    )
    assert res.status == "optimal"
    assert res.value == pytest.approx(-2.25)
    assert res.x is not None
    np.testing.assert_allclose(res.x, [0.25, 0.0, 0.75], atol=1e-8)


def test_redundant_equality_rows_are_dropped() -> None:
    # The same constraint twice: phase 1 must pivot out / drop the redundant row, not fail.
    res = solve_lp(
        [1.0, 2.0],
        a_eq=[[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]],
        b_eq=[1.0, 1.0, 2.0],
    )
    assert res.status == "optimal"
    assert res.value == pytest.approx(1.0)


def test_duals_on_binding_inequalities() -> None:
    # min -x1 - x2 s.t. x1 + 2 x2 <= 4, 3 x1 + x2 <= 6: y solves A^T y = c -> y = (-0.4, -0.2),
    # i.e. relaxing b_1 by 1 moves the optimum from -14/5 to -16/5.
    res = solve_lp([-1.0, -1.0], a_ub=[[1.0, 2.0], [3.0, 1.0]], b_ub=[4.0, 6.0])
    assert res.status == "optimal"
    assert res.dual_ub is not None
    np.testing.assert_allclose(res.dual_ub, [-0.4, -0.2], atol=1e-9)


def test_dual_is_zero_for_slack_constraint() -> None:
    # The cap x1 <= 10 is never binding at the optimum of the simplex problem.
    res = solve_lp(
        [3.0, 1.0, 2.0],
        a_ub=[[1.0, 0.0, 0.0]],
        b_ub=[10.0],
        a_eq=[[1.0, 1.0, 1.0]],
        b_eq=[1.0],
    )
    assert res.status == "optimal"
    assert res.dual_ub is not None
    np.testing.assert_allclose(res.dual_ub, [0.0], atol=1e-9)


def test_duals_none_without_inequalities() -> None:
    res = solve_lp([1.0, 1.0], a_eq=[[1.0, 1.0]], b_eq=[1.0])
    assert res.status == "optimal"
    assert res.dual_ub is None


def test_duals_match_finite_differences() -> None:
    # Perturb each b_j; the value change must match the reported dual (smooth point).
    c = [-3.0, 0.0, -2.0]
    a_ub = [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]
    b_ub = np.array([0.25, 0.9])
    a_eq, b_eq = [[1.0, 1.0, 1.0]], [1.0]
    base = solve_lp(c, a_ub=a_ub, b_ub=b_ub, a_eq=a_eq, b_eq=b_eq)
    assert base.status == "optimal" and base.dual_ub is not None and base.value is not None
    h = 1e-6
    for j in range(2):
        bumped = b_ub.copy()
        bumped[j] += h
        res = solve_lp(c, a_ub=a_ub, b_ub=bumped, a_eq=a_eq, b_eq=b_eq)
        assert res.value is not None
        fd = (res.value - base.value) / h
        assert fd == pytest.approx(base.dual_ub[j], abs=1e-6)


def _pricing_cce_program() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The CCE program of a 19x19 differentiated-price game (E9's instance).

    Two sellers with costs (0.1, 0.2) on a 0.05..0.95 price grid; one buyer with valuations
    i.i.d. U[0,1] buys from whoever maximises ``v_i - p_i`` when that surplus is nonnegative.
    Its CCE polytope is the single Nash profile (0.50, 0.55), where seller 1 earns 0.1595 --
    a nonempty but zero-width polytope whose many near-parallel constraints ill-condition the
    simplex bases.
    """
    prices = np.round(np.arange(0.05, 0.9501, 0.05), 10)

    def allocation(own: float, other: float) -> float:
        d = other - own
        start, end = min(max(own, -d), 1.0), min(max(own, 1.0 - d), 1.0)
        ramp = 0.5 * (end**2 - start**2) + d * (end - start) if end > start else 0.0
        return ramp + max(0.0, 1.0 - end)

    u1 = np.array([[(p - 0.1) * allocation(p, q) for q in prices] for p in prices])
    u2 = np.array([[(q - 0.2) * allocation(q, p) for q in prices] for p in prices])
    deviations = [(u1[a, :][None, :] - u1).ravel() for a in range(len(prices))]
    deviations += [(u2[:, a][:, None] - u2).ravel() for a in range(len(prices))]
    return u1.ravel(), np.asarray(deviations, dtype=np.float64), u2.ravel()


def test_degenerate_pricing_polytope_is_not_reported_infeasible() -> None:
    # Regression: 800+ degenerate pivots on ill-conditioned bases drifted the tableau far enough
    # that phase 1 stalled at objective 1.0 and the LP was misreported as infeasible.
    objective, deviation_gains, _ = _pricing_cce_program()
    n = objective.size
    res = solve_lp(
        objective,
        a_ub=deviation_gains,
        b_ub=np.zeros(deviation_gains.shape[0]),
        a_eq=np.ones((1, n)),
        b_eq=[1.0],
    )
    assert res.status == "optimal"
    assert res.value == pytest.approx(0.1595, abs=1e-9)

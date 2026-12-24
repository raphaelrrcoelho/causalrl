"""localize_mechanism_shift: find which mechanisms moved, rather than being told."""

from __future__ import annotations

import numpy as np
import pytest

from causalrl import (
    CausalGraph,
    DynamicsGraph,
    FactoredTransitions,
    Kind,
    identify_transport,
    localize_dynamics_shift,
)
from causalrl.transport.localize import localize_mechanism_shift, regression_shift


def _chain_data(
    *, n: int, seed: int, p_x: float, y_shift: float, z_coef: float = 0.7
) -> dict[str, np.ndarray]:
    """X -> Y -> Z. ``p_x`` moves X's mechanism; ``y_shift`` moves Y's; Z's is always the same."""
    rng = np.random.default_rng(seed)
    x = (rng.random(n) < p_x).astype(np.int_)
    y = (rng.random(n) < 0.2 + 0.5 * x + y_shift).astype(np.int_)
    z = (rng.random(n) < 0.15 + z_coef * y).astype(np.int_)
    return {"X": x, "Y": y, "Z": z}


def _graph() -> CausalGraph:
    return CausalGraph(directed_edges=[("X", "Y"), ("Y", "Z")], nodes=["X", "Y", "Z"])


def test_it_finds_the_one_mechanism_that_moved() -> None:
    """Only X's marginal changes; Y's and Z's conditionals are identical."""
    source = _chain_data(n=6000, seed=0, p_x=0.3, y_shift=0.0)
    target = _chain_data(n=6000, seed=1, p_x=0.8, y_shift=0.0)

    report = localize_mechanism_shift({"source": source, "target": target}, graph=_graph())

    assert report.selection == frozenset({"X"})
    assert report.invariant == frozenset({"Y", "Z"})


def test_it_finds_a_shifted_conditional_not_just_a_shifted_marginal() -> None:
    """Y's marginal moves in the first test only because X's did. Here Y's MECHANISM moves."""
    source = _chain_data(n=6000, seed=2, p_x=0.5, y_shift=0.0)
    target = _chain_data(n=6000, seed=3, p_x=0.5, y_shift=0.25)

    report = localize_mechanism_shift({"source": source, "target": target}, graph=_graph())

    assert "Y" in report.selection
    assert "X" not in report.selection  # its mechanism is untouched


def test_no_shift_is_reported_when_the_regimes_agree() -> None:
    source = _chain_data(n=5000, seed=4, p_x=0.4, y_shift=0.0)
    target = _chain_data(n=5000, seed=5, p_x=0.4, y_shift=0.0)

    report = localize_mechanism_shift({"source": source, "target": target}, graph=_graph())

    assert report.selection == frozenset()
    assert report.certificate().kind is Kind.EMPIRICAL


def test_the_selection_set_plugs_into_identify_transport() -> None:
    """The loop closes: what this emits is exactly what the transport algorithm consumes."""
    source = _chain_data(n=4000, seed=6, p_x=0.3, y_shift=0.0)
    target = _chain_data(n=4000, seed=7, p_x=0.85, y_shift=0.0)

    report = localize_mechanism_shift({"source": source, "target": target}, graph=_graph())
    estimand = identify_transport(_graph(), ["Y"], ["Z"], report.selection)

    assert estimand.render()


def test_the_certificate_is_empirical_and_reports_every_p_value() -> None:
    """Failing to reject invariance is not proof of it, and multiplicity is the caller's call."""
    source = _chain_data(n=3000, seed=8, p_x=0.3, y_shift=0.0)
    target = _chain_data(n=3000, seed=9, p_x=0.7, y_shift=0.0)

    report = localize_mechanism_shift({"source": source, "target": target}, graph=_graph())
    cert = report.certificate()

    assert cert.kind is Kind.EMPIRICAL
    multiplicity = next(a for a in cert.assumptions if a.name == "no-multiplicity-correction")
    assert multiplicity.diagnostic is not None
    assert set(multiplicity.diagnostic) == {"X", "Y", "Z"}
    assert len(report.shifts) == 3  # every node reported, not only the rejections
    assert "SHIFTED" in report.summary() or "invariant" in report.summary()


def test_it_refuses_a_single_regime_and_missing_columns() -> None:
    data = _chain_data(n=100, seed=10, p_x=0.5, y_shift=0.0)
    with pytest.raises(ValueError, match="at least 2 regimes"):
        localize_mechanism_shift({"only": data}, graph=_graph())
    with pytest.raises(KeyError, match="missing column"):
        localize_mechanism_shift({"a": data, "b": {"X": data["X"], "Y": data["Y"]}}, graph=_graph())


# ---------------------------------------------------------------------- continuous columns


def _continuous(seed: int, *, slope: float = 1.0, noise: float = 0.3, scale: float = 1.0):  # type: ignore[no-untyped-def]
    """X -> Y, both continuous. ``scale`` shrinks the units, which truncation cannot survive."""
    rng = np.random.default_rng(seed)
    x = scale * rng.standard_normal(1500)
    return {"X": x, "Y": slope * x + noise * scale * rng.standard_normal(1500)}


_XY = CausalGraph(directed_edges=[("X", "Y")])


@pytest.mark.parametrize("scale", [0.2, 1.0, 1000.0])
def test_regression_method_finds_a_flipped_slope_in_any_units(scale: float) -> None:
    data = {"a": _continuous(0, scale=scale), "b": _continuous(1, slope=-1.0, scale=scale)}
    report = localize_mechanism_shift(data, graph=_XY, method="regression")
    assert report.selection == frozenset({"Y"})
    assert identify_transport(_XY, ["X"], ["Y"], report.selection)


def test_regression_method_separates_a_noisier_mechanism_from_a_moved_one() -> None:
    data = {"a": _continuous(0), "b": _continuous(1, noise=0.6)}
    report = localize_mechanism_shift(data, graph=_XY, method="regression")
    shift = next(s for s in report.shifts if s.node == "Y")
    assert shift.shifted and shift.spread_p_value is not None and shift.mean_p_value is not None
    assert shift.spread_p_value < 1e-6 < 0.01 < shift.mean_p_value
    assert "spread p=" in report.summary()


def test_unknown_method_is_rejected() -> None:
    data = _continuous(0)
    with pytest.raises(ValueError, match="unknown method"):
        localize_mechanism_shift({"a": data, "b": data}, graph=_XY, method="gcm")  # type: ignore[arg-type]


# ---------------------------------------------------------------------- logged transitions

_DYNAMICS = DynamicsGraph.from_parents(
    ("x", "y"), ("a",), {"x": ["x", "a"], "y": ["y", "x"], "reward": ["x"]}
)


def _transitions(
    seed: int,
    n: int,
    *,
    push: float = 0.4,
    noise: float = 0.3,
    policy: float = 0.5,
    rho: float = 0.0,
    exact_reward: bool = False,
) -> FactoredTransitions:
    rng = np.random.default_rng(seed)
    a = (rng.random(n) < policy).astype(np.int64)
    s, e = np.zeros((n + 1, 2)), np.zeros(3)
    r = np.zeros(n)
    for t in range(n):
        e = rho * e + np.sqrt(1 - rho**2) * rng.standard_normal(3)
        r[t] = -((s[t, 0] - 1.0) ** 2) + (0.0 if exact_reward else 0.2 * e[2])
        s[t + 1, 0] = 0.8 * s[t, 0] + push * (2 * a[t] - 1) + 0.3 * e[0]
        s[t + 1, 1] = 0.7 * s[t, 1] + 0.5 * s[t, 0] + noise * e[1]
    return FactoredTransitions(
        states=s[:-1],
        actions=a,
        rewards=r,
        next_states=s[1:],
        state_names=("x", "y"),
        n_actions=2,
    )


def test_a_weaker_action_is_found_from_a_hundred_target_steps() -> None:
    logs = {"train": _transitions(0, 1500), "deploy": _transitions(1, 100, push=0.1)}
    report = localize_dynamics_shift(logs, _DYNAMICS)
    assert report.selection == frozenset({"x'"})
    assert report.alpha == pytest.approx(0.05 / 3)
    names = {a.name for a in report.certificate().assumptions}
    assert "bonferroni-correction" in names and "no-multiplicity-correction" not in names


def test_a_different_policy_is_not_a_different_environment() -> None:
    false = [
        localize_dynamics_shift(
            {
                "train": _transitions(s, 800, exact_reward=True),
                "deploy": _transitions(100 + s, 300, policy=0.9, exact_reward=True),
            },
            _DYNAMICS,
        ).selection
        for s in range(20)
    ]
    assert sum(bool(f) for f in false) <= 3


def test_a_short_log_with_serial_noise_is_not_called_a_shift() -> None:
    # The variance has to come from the short log itself: pooled, its few slow swings look certain.
    false = [
        localize_dynamics_shift(
            {"train": _transitions(s, 800, rho=0.8), "deploy": _transitions(100 + s, 40, rho=0.8)},
            _DYNAMICS,
        ).selection
        for s in range(20)
    ]
    assert sum(bool(f) for f in false) <= 2


def test_a_short_first_log_does_not_make_the_second_look_shifted() -> None:
    # The mechanism is fitted on the first log; its own estimation error is not a shift.
    false = [
        localize_dynamics_shift(
            {
                "train": _transitions(s, 150, rho=0.8),
                "deploy": _transitions(100 + s, 1500, rho=0.8),
            },
            _DYNAMICS,
        ).selection
        for s in range(20)
    ]
    assert sum(bool(f) for f in false) <= 3


def _rate(field: str, *, n_target: int, target_noise: float, n_parents: int = 2) -> float:
    """Share of 60 runs with ``field`` below 0.05 when the *mean* mechanism is the same."""
    hits = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        n = 600 + n_target
        regime = np.repeat([0, 1], [600, n_target])
        x = rng.standard_normal((n, n_parents))
        y = x[:, 0] + rng.standard_normal(n) * np.where(regime == 1, target_noise, 1.0)
        parents = {f"p{i}": x[:, i : i + 1] for i in range(n_parents)}
        shift = regression_shift("y", y, parents, regime, alpha=0.05, noise="independent")
        hits += getattr(shift, field) < 0.05
    return hits / 60


def test_a_noisier_short_log_does_not_count_as_a_moved_mean() -> None:
    assert _rate("mean_p_value", n_target=100, target_noise=3.0) <= 0.15
    assert _rate("spread_p_value", n_target=100, target_noise=3.0) == 1.0


def test_a_short_log_does_not_look_quieter_for_being_overfitted() -> None:
    # Ten coefficients on 24 rows shrink the residuals by a quarter unless that is corrected for.
    assert _rate("spread_p_value", n_target=24, target_noise=1.0, n_parents=3) <= 0.15


def test_a_hidden_influence_plus_a_new_policy_does_look_like_a_shift() -> None:
    # The recorded negative. Nothing in the environment moved, but the unlogged influence relates to
    # x differently under the new policy, so x' given (x, a) really does differ. No test on these
    # columns can tell the two apart; the report says which nodes are open to that reading.
    logs = {
        "train": _transitions(0, 3000, rho=0.8),
        "deploy": _transitions(1, 3000, rho=0.8, policy=0.95),
    }
    report = localize_dynamics_shift(logs, _DYNAMICS)
    shift = next(s for s in report.shifts if s.node == "x'")
    assert shift.shifted and shift.dependent_noise
    assert "possibly a hidden influence" in report.summary()


def test_dynamics_shift_rejects_bad_arguments() -> None:
    log = _transitions(0, 50)
    with pytest.raises(ValueError, match="at least 2 regimes"):
        localize_dynamics_shift({"only": log}, _DYNAMICS)
    with pytest.raises(ValueError, match="alpha"):
        localize_dynamics_shift({"a": log, "b": log}, _DYNAMICS, alpha=0.0)
    with pytest.raises(ValueError, match="unknown test"):
        localize_dynamics_shift({"a": log, "b": log}, _DYNAMICS, test="gcm")  # type: ignore[arg-type]
    other = DynamicsGraph.from_parents(("p", "q"), ("a",), {})
    with pytest.raises(ValueError, match="different coordinates"):
        localize_dynamics_shift({"a": log, "b": log}, other)

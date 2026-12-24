"""Edge tests on logs whose noise is serially correlated, and the shared factorisation they use."""

from __future__ import annotations

import numpy as np
import pytest

from causalrl import (
    DistractorReachEnv,
    FactoredTransitions,
    collect_transitions,
    learn_dynamics_graph,
)
from causalrl._stats import f_sf
from causalrl.discovery.ci_continuous import (
    gcm_test,
    gcm_tests,
    held_out_residuals,
    partial_f_test,
    partial_f_tests,
    serial_correlation_test,
)

_STATES = ("x0", "x1", "x2")
_TRUE = {(s, f"{s}'") for s in _STATES} | {("a", "x0'"), ("x0", "reward")}


def _log(seed: int, rho: float, n: int = 1000) -> FactoredTransitions:
    """Three independent coordinates, one of them actuated; noise is AR(1) with coefficient rho."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((n, 4))
    noise = np.empty_like(white)
    noise[0] = white[0]
    for t in range(1, n):
        noise[t] = rho * noise[t - 1] + np.sqrt(1 - rho**2) * white[t]
    a = rng.integers(0, 2, n)
    s = np.zeros((n + 1, 3))
    for t in range(n):
        s[t + 1] = 0.8 * s[t] + 0.3 * noise[t, :3]
        s[t + 1, 0] += 0.3 * a[t]
    return FactoredTransitions(
        states=s[:-1],
        actions=a,
        rewards=s[:-1, 0] + 0.5 * noise[:, 3],
        next_states=s[1:],
        state_names=_STATES,
        n_actions=2,
    )


def _false_edge_rate(
    rho: float, noise: str, *, seeds: int = 25, n: int = 1000, **kwargs: object
) -> float:
    false = 0
    for seed in range(seeds):
        graph = learn_dynamics_graph(_log(seed, rho, n), noise=noise, **kwargs)  # type: ignore[arg-type]
        assert set(graph.edges()) >= _TRUE
        false += bool(set(graph.edges()) - _TRUE)
    return false / seeds


def test_serial_noise_makes_the_plain_test_invent_edges_and_the_default_does_not() -> None:
    assert _false_edge_rate(0.8, "independent") > 0.6  # the failure this exists for
    assert _false_edge_rate(0.8, "auto") <= 0.2


def test_the_linear_test_is_protected_too() -> None:
    assert _false_edge_rate(0.8, "independent", test="linear") > 0.3
    assert _false_edge_rate(0.8, "auto", test="linear") <= 0.12


def test_a_short_log_is_protected_as_well() -> None:
    # In-sample residuals understate slow noise, more so the shorter the log: with them in place of
    # the held-out ones this rate is about one half.
    assert _false_edge_rate(0.8, "auto", n=300) <= 0.2


def test_gcm_holds_its_level_on_independent_noise() -> None:
    # A fixed light penalty with 200 features overfits both regressions, and the product of their
    # errors then rejects about twice as often as it should.
    p = [gcm_tests(*_null_blocks(seed)).p_value.ravel() for seed in range(20)]
    assert np.mean(np.concatenate(p) < 0.05) < 0.08


def _null_blocks(seed: int) -> tuple[list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((600, 4))
    return [x[:, :1], x[:, 1:2], x[:, 2:3], x[:, 3:]], rng.standard_normal((600, 5))


def test_the_graph_names_the_outputs_with_serial_noise() -> None:
    marked = learn_dynamics_graph(_log(0, 0.8))
    assert set(marked.dependent_noise) == {"x0'", "x1'", "x2'", "reward"}
    assert "missing a slow influence, or the test too rigid" in marked.summary()
    clean = learn_dynamics_graph(_log(0, 0.0), noise="independent")
    assert clean.dependent_noise == ()
    assert "serially correlated" not in clean.summary()


def test_an_output_not_flagged_gets_exactly_the_plain_test() -> None:
    flagged = 0
    for seed in range(10):
        data = _log(seed, 0.0)
        auto, plain = learn_dynamics_graph(data), learn_dynamics_graph(data, noise="independent")
        flagged += len(auto.dependent_noise)
        for ours, reference in zip(auto.tests, plain.tests, strict=True):
            if ours.target not in auto.dependent_noise:
                assert ours == reference
    assert flagged <= 6  # of 40 clean outputs, checked at the 5% level


def test_a_short_clean_log_is_not_flagged_for_being_fitted_closely() -> None:
    # 45 coefficients on 150 rows push the residuals of independent noise towards negative
    # correlation; tested two-sided, more than half of these clean outputs were flagged.
    flagged = 0
    for seed in range(10):
        log = collect_transitions(DistractorReachEnv(seed=seed), 150, seed=seed)
        flagged += len(learn_dynamics_graph(log).dependent_noise)
    assert flagged <= 8  # of 80


def test_alternating_noise_is_the_documented_blind_side() -> None:
    signs = np.where(np.arange(400) % 2 == 0, 1.0, -1.0)[:, None]
    assert serial_correlation_test(np.abs(signs))[0] < 1e-6
    assert serial_correlation_test(signs)[0] > 0.5


def test_shuffling_a_log_hides_the_dependence() -> None:
    # The documented limit: the check reads row order, so a shuffled log looks independent.
    data = _log(0, 0.8)
    shuffled = data.subset(np.random.default_rng(0).permutation(len(data)))
    assert len(learn_dynamics_graph(data).dependent_noise) == 4
    assert len(learn_dynamics_graph(shuffled).dependent_noise) <= 1


def test_serial_correlation_stops_at_episode_boundaries() -> None:
    # Two-step episodes whose second step repeats the first's noise: correlated within, not across.
    rng = np.random.default_rng(0)
    first = rng.standard_normal(400)
    u = np.column_stack([first, first]).ravel()[:, None]
    within = np.repeat(np.arange(400), 2)
    assert serial_correlation_test(u, episodes=within)[0] < 1e-6
    assert serial_correlation_test(u, episodes=np.arange(800))[0] == 1.0  # nothing to look back at


def test_an_exact_mechanism_gets_its_true_parents_whatever_the_noise_model() -> None:
    # Rounding error has patterns; compared with itself it would pass for an edge.
    data = _log(1, 0.0)
    exact = FactoredTransitions(
        states=data.states,
        actions=data.actions,
        rewards=-((data.states[:, 0] - 1.0) ** 2),
        next_states=data.next_states,
        state_names=_STATES,
        n_actions=2,
    )
    for noise in ("auto", "independent", "dependent"):
        graph = learn_dynamics_graph(exact, noise=noise)  # type: ignore[arg-type]
        assert graph.parents_of("reward") == {"x0"}


@pytest.mark.parametrize("degree", [1, 2])
def test_one_table_matches_separate_nested_regressions(degree: int) -> None:
    rng = np.random.default_rng(0)
    n = 400
    x = rng.standard_normal((n, 3))
    binary = (rng.random((n, 1)) < 0.4).astype(float)  # its square is collinear with it
    copy = x[:, :1].copy()  # adds nothing beyond x0, and x0 nothing beyond it
    blocks = [x[:, :1], x[:, 1:2], x[:, 2:], binary, copy]
    y = np.column_stack([x[:, 1] + binary[:, 0], x[:, 2] ** 2]) + rng.standard_normal((n, 2))
    table = partial_f_tests(blocks, y, degree=degree, noise="independent")

    def rss(design: np.ndarray, target: np.ndarray) -> tuple[float, int]:
        coef, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        return float(np.sum((target - design @ coef) ** 2)), int(rank)

    def expand(parts: list[np.ndarray]) -> np.ndarray:
        z = np.column_stack(parts)
        cols = [np.ones((n, 1)), z]
        if degree == 2:
            cols += [z[:, i : i + 1] * z[:, i:] for i in range(z.shape[1])]
        return np.column_stack(cols)

    full = expand(blocks)
    for i in range(len(blocks)):
        reduced = expand([b for j, b in enumerate(blocks) if j != i])
        for k in range(2):
            (rss1, rank1), (rss0, rank0) = rss(full, y[:, k]), rss(reduced, y[:, k])
            assert table.df[i] == rank1 - rank0
            expected = (n - rank1) * np.log(rss0 / rss1) if rank1 > rank0 else 0.0
            assert table.statistic[i, k] == pytest.approx(expected, rel=1e-8, abs=1e-8)
    assert table.p_value[0, 0] == 1.0 and table.p_value[4, 0] == 1.0  # the duplicated pair


def test_single_pair_tests_agree_with_their_tables() -> None:
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((300, 3)), rng.standard_normal(300)
    blocks = [x[:, :1], x[:, 1:2], x[:, 2:]]
    assert partial_f_test(x[:, :1], x[:, 1:], y).p_value == pytest.approx(
        partial_f_tests(blocks, y).p_value[0, 0]
    )
    assert gcm_test(x[:, :1], x[:, 1:], y).p_value == pytest.approx(
        gcm_tests(blocks, y).p_value[0, 0]
    )


def test_held_out_residuals_match_refitting_without_the_block() -> None:
    rng = np.random.default_rng(2)
    x = np.column_stack([np.ones(60), rng.standard_normal((60, 2))])
    y = rng.standard_normal((60, 1))
    q, _ = np.linalg.qr(x)
    got = held_out_residuals(q, y - q @ (q.T @ y), n_blocks=6)
    for block in range(6):
        rows = np.arange(60) // 10 == block
        coef = np.linalg.lstsq(x[~rows], y[~rows], rcond=None)[0]
        np.testing.assert_allclose(got[rows], y[rows] - x[rows] @ coef, atol=1e-10)


def test_f_tail_matches_known_quantiles() -> None:
    assert f_sf(4.0012, 1, 60) == pytest.approx(0.05, abs=1e-5)
    assert f_sf(3.3258, 5, 10) == pytest.approx(0.05, abs=1e-5)
    assert f_sf(4.8491, 10, 10) == pytest.approx(0.01, abs=1e-5)
    assert f_sf(0.0, 3, 9) == 1.0
    assert f_sf(1e6, 2, 40) < 1e-60


def test_unknown_noise_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown noise"):
        learn_dynamics_graph(_log(0, 0.0, n=100), noise="ar1")  # type: ignore[arg-type]

"""Edge tests for a dynamics graph: does input ``x`` carry information about output ``y`` beyond the
other inputs?

In a factored MDP without instantaneous effects every input ``(s_t, a_t)`` precedes every output
``(s_{t+1}, r_t)``, so the parents of an output are exactly the inputs it is *not* conditionally
independent of given all the others (under causal sufficiency and faithfulness). One test per
``(input, output)`` pair, conditioning on the full remaining input set, decides the graph -- no
search over conditioning sets, unlike PC. That is the structural fact the dynamics learner exploits.

The tests are regression comparisons of a *reduced* model (the other inputs) against a *full* one
(the other inputs plus ``x``), and the one thing that makes such a test trustworthy is that the
reduced model is flexible enough. If it is misspecified -- a clipped or quadratic mechanism fit by
a line -- its residual is a nonlinear function of the other inputs, and any ``x`` correlated with
them "explains" part of it: a false edge. So the tests differ in how much nonlinearity the
conditioning absorbs. All are numpy-only (the project carries no SciPy dependency):

* ``degree=1`` (:func:`partial_f_test`) -- nested ordinary least squares; exact for
  linear-Gaussian mechanisms.
* ``degree=2`` -- the same likelihood-ratio test with both models expanded to second order
  (squares and pairwise interactions), so a curved mechanism no longer leaks into a false edge
  and an interaction with ``x`` counts as dependence on ``x``.
* :func:`gcm_test` -- the generalised covariance measure (Shah & Peters 2020): regress *both* ``y``
  and ``x`` on the other inputs with a flexible learner and test the correlation of the residuals.
  For mechanisms no low-order polynomial captures. (A leave-one-covariate-out comparison of two
  random-feature regressions is the obvious alternative and was rejected: the model with ``x``
  also has more capacity in every other direction, and it rejects nearly every null.)

**Rows of a log are not independent draws.** The chi-square tails assume the noise of one row says
nothing about the next. Conditioning on a Markov state gives that; a slow influence the state does
not record -- drift, an unlogged operator, a hemodynamic response -- breaks it, and since the inputs
of a trajectory are autocorrelated too, the plain tests then see far more evidence than there is.
``noise`` says what to do about it:

* ``"independent"`` -- the plain tests.
* ``"dependent"`` -- the same test direction, with its variance estimated by the equal-weighted
  cosine (EWC) long-run variance and compared to an ``F`` tail. Lazarus, Lewis, Stock & Watson, *HAR
  Inference: Recommendations for Practice*, Journal of Business & Economic Statistics 2018.
* ``"auto"`` (the default) -- a test of the residuals for positive serial correlation picks between
  the two, per output. On a log with independent noise the result is the plain test's.

Both of the last two read the *row order*: the rows of an episode must be in time order. A shuffled
log hides the dependence without removing it, and nothing computed from it can say so.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from causalrl._basis import cosine_basis, cosine_map
from causalrl._stats import chi2_sf, f_sf, normal_sf
from causalrl._typing import FloatArray, IntArray

__all__ = [
    "EdgeTestResult",
    "EdgeTestTable",
    "NoiseModel",
    "chi2_sf",
    "dependent_wald",
    "gcm_test",
    "gcm_tests",
    "held_out_residuals",
    "long_run_covariance",
    "partial_f_test",
    "partial_f_tests",
    "serial_correlation_test",
]

NoiseModel = Literal["auto", "independent", "dependent"]

SERIAL_LAGS = 5
"""Lags the serial-correlation test looks back. One would miss a small slow component under a
larger white one, whose first autocorrelation is tiny but whose first five add up."""

SERIAL_ALPHA = 0.05
"""Level at which ``noise="auto"`` switches an output to the dependent-noise test. Uncorrected on
purpose: a needless switch costs a little power, a missed one costs false edges."""


@dataclass(frozen=True)
class EdgeTestResult:
    """One conditional-independence test of an input against an output.

    ``statistic`` is a likelihood ratio (or Wald) chi-square under independent noise and an ``F``
    under dependent noise, so compare tests by ``p_value``.
    """

    statistic: float
    p_value: float


@dataclass(frozen=True)
class EdgeTestTable:
    """Every input block against every output: ``statistic[i, k]`` and ``p_value[i, k]``.

    ``df[i]`` is the number of directions block ``i`` adds to the others -- the degrees of freedom
    of its tests, ``0`` for a redundant block. ``dependent[k]`` records that output ``k`` was tested
    with the dependent-noise variance.
    """

    statistic: FloatArray
    p_value: FloatArray
    df: IntArray
    dependent: NDArray[np.bool_]

    def result(self, block: int, output: int) -> EdgeTestResult:
        return EdgeTestResult(
            float(self.statistic[block, output]), float(self.p_value[block, output])
        )


def _standardise(z: FloatArray) -> FloatArray:
    if z.shape[1] == 0:
        return z
    sd = z.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (z - z.mean(axis=0)) / sd


def _as_columns(x: FloatArray) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    return arr[:, None] if arr.ndim == 1 else arr


def _check_noise(noise: str) -> None:
    if noise not in ("auto", "independent", "dependent"):
        raise ValueError(f"unknown noise {noise!r}; use 'auto', 'independent' or 'dependent'")


# --------------------------------------------------------------------------------------------------
# Serially dependent noise
# --------------------------------------------------------------------------------------------------
def _lagged(u: FloatArray, lag: int, episodes: IntArray | None) -> FloatArray:
    """``u`` shifted down by ``lag`` rows, zero where the source row is in another episode."""
    out = np.zeros_like(u)
    out[lag:] = u[:-lag]
    if episodes is not None:
        out[lag:][episodes[lag:] != episodes[:-lag]] = 0.0
    return out


def serial_correlation_test(
    residuals: FloatArray,
    basis: FloatArray | None = None,
    *,
    episodes: IntArray | None = None,
    lags: int = SERIAL_LAGS,
) -> FloatArray:
    """One-sided p-value per column of ``residuals`` for positive serial correlation (time order).

    A Breusch-Godfrey test in one direction: regress the residual on the *sum* of its last ``lags``
    values and on the design that produced it (``basis``, an orthonormal basis of its columns). The
    design has to be in there because it contains the previous output -- ``s_t`` is an input to
    ``s_{t+1}`` -- which absorbs part of the autocorrelation and blinds a plain residual
    autocorrelation or Durbin-Watson test.

    One-sided because only persistence matters here, and only its opposite arises by itself.
    Persistent noise under persistent inputs is what makes a plain test overconfident. Fitting many
    slow-moving columns pushes the residuals of perfectly independent noise towards *negative*
    correlation, which a two-sided test on a few hundred rows reports as a finding. What
    this gives up is alternating noise, which goes unnoticed.
    """
    u = _as_columns(residuals)
    n, k = u.shape
    out = np.ones(k, dtype=np.float64)
    lags = min(lags, max(n // 10, 1))
    past = np.sum([_lagged(u, lag, episodes) for lag in range(1, lags + 1)], axis=0)
    if basis is not None:
        past = past - basis @ (basis.T @ past)
    for j in range(k):
        scale = math.sqrt(float(u[:, j] @ u[:, j]) * float(past[:, j] @ past[:, j]) / n)
        if scale > 0.0:
            out[j] = normal_sf(float(u[:, j] @ past[:, j]) / scale)
    return out


def held_out_residuals(basis: FloatArray, resid: FloatArray, *, n_blocks: int = 20) -> FloatArray:
    """Each row's residual from the least-squares fit that left its block of the log out.

    A regression on autocorrelated inputs soaks up the slow part of autocorrelated noise -- the part
    a long-run variance is made of -- so its in-sample residuals understate the variance badly, by
    far more than the usual ``n / (n - p)``. Leaving out contiguous blocks undoes that (the block
    jackknife). No refit is needed: with ``U`` the design's orthonormal ``basis`` and ``T`` a block,
    the held-out residual is ``(I - U_T U_T')^{-1} e_T``.
    """
    n, r = basis.shape
    out = np.empty_like(resid)
    n_blocks = min(n_blocks, n)
    for i in range(n_blocks):
        rows = slice(i * n // n_blocks, (i + 1) * n // n_blocks)
        u, e = basis[rows], resid[rows]
        size = int(u.shape[0])
        if size <= r:
            out[rows] = np.linalg.lstsq(np.eye(size) - u @ u.T, e, rcond=1e-10)[0]
        else:
            inner = np.linalg.lstsq(np.eye(r) - u.T @ u, u.T @ e, rcond=1e-10)[0]
            out[rows] = e + u @ inner
    return out


def long_run_covariance(scores: FloatArray, *, n_tested: int) -> tuple[FloatArray, int]:
    """Covariance of ``scores.sum(axis=0)`` when the rows are serially dependent, and its ``b``.

    Equal-weighted cosine estimator: the average periodogram of ``scores`` over the first
    ``b = 0.41 n^(2/3)`` cosine frequencies (at least twice ``n_tested``, or the ``F`` below has no
    degrees of freedom). The cosines are orthogonal to a constant, so a non-zero mean of the scores
    -- the effect being tested -- does not enter its own variance.
    """
    n = scores.shape[0]
    b = min(max(math.ceil(0.41 * n ** (2.0 / 3.0)), 2 * n_tested), n - 1)
    freq: FloatArray = np.arange(1, b + 1, dtype=np.float64)
    # A cosine transform by zero-padded FFT: O(n log n), and no (n, b) matrix of cosines.
    spectrum = np.fft.rfft(scores, n=2 * n, axis=0)[1 : b + 1]
    turn = np.exp(-0.5j * math.pi * freq / n)[:, None]
    waves: FloatArray = np.asarray(math.sqrt(2.0) * (turn * spectrum).real, dtype=np.float64)
    return np.asarray(waves.T @ waves, dtype=np.float64) / b, b


def dependent_wald(total: FloatArray, cov: FloatArray, b: int) -> tuple[float, float]:
    """``F(m, b - m + 1)`` statistic and p-value that ``total`` has mean zero, given its ``cov``."""
    m = total.shape[0]
    if b < m:
        return 0.0, 1.0
    wald = float(total @ np.linalg.lstsq(cov, total, rcond=None)[0])
    f = wald * (b - m + 1) / (b * m)
    return f, f_sf(f, m, b - m + 1)


def _choose_dependent(
    noise: NoiseModel, residuals: FloatArray, basis: FloatArray | None, episodes: IntArray | None
) -> NDArray[np.bool_]:
    k = residuals.shape[1]
    if noise != "auto":
        return np.array([noise == "dependent"] * k, dtype=np.bool_)
    p = serial_correlation_test(residuals, basis, episodes=episodes)
    return np.asarray(p < SERIAL_ALPHA, dtype=np.bool_)


# --------------------------------------------------------------------------------------------------
# Nested least squares
# --------------------------------------------------------------------------------------------------
def _expand(z: FloatArray, degree: int) -> tuple[FloatArray, IntArray]:
    """Intercept plus ``z`` (and squares and pairwise products for ``degree=2``).

    Also returns, per design column, the two columns of ``z`` it is built from (``-1`` for none), so
    dropping an input is dropping every design column that mentions it.
    """
    n, d = z.shape
    cols = [np.ones((n, 1)), z]
    src = [(-1, -1), *((i, i) for i in range(d))]
    if degree == 2 and d:
        cols.append(z**2)
        src.extend((i, i) for i in range(d))
        for i in range(d - 1):
            cols.append(z[:, i : i + 1] * z[:, i + 1 :])
            src.extend((i, j) for j in range(i + 1, d))
    return np.column_stack(cols), np.asarray(src, dtype=np.int64)


class _Design:
    """One factorisation of a full design, from which any group of columns can be dropped.

    Comparing the full model with the one lacking a group ``S`` needs only the directions ``S`` adds
    to the span of the other columns. With the design ``U diag(s) V'``, a direction ``U c`` is
    orthogonal to every remaining column exactly when ``diag(s) c`` is orthogonal to those rows of
    ``V``, i.e. lies in the span of ``S``'s rows with singular value one. So one SVD serves every
    group and every output, where refitting costs two regressions per pair.
    """

    def __init__(self, design: FloatArray) -> None:
        u, s, vt = np.linalg.svd(design, full_matrices=False)
        cutoff = float(s[0]) * max(design.shape) * float(np.finfo(np.float64).eps)
        rank = int(np.sum(s > cutoff))
        self.basis: FloatArray = u[:, :rank]
        self._s: FloatArray = s[:rank]
        self._vt: FloatArray = vt[:rank]
        self.dof = design.shape[0] - rank

    def added_by(self, columns: NDArray[np.bool_]) -> FloatArray:
        """``(n, df)`` orthonormal basis of what ``columns`` add to the span of the rest."""
        w, s, _ = np.linalg.svd(self._vt[:, columns], full_matrices=False)
        w = w[:, s > 1.0 - 1e-8]
        if w.shape[1] == 0:
            return np.zeros((self.basis.shape[0], 0))
        c, _ = np.linalg.qr(w / self._s[:, None])
        return np.asarray(self.basis @ c, dtype=np.float64)


def partial_f_tests(
    blocks: Sequence[FloatArray],
    y: FloatArray,
    *,
    degree: int = 1,
    given: FloatArray | None = None,
    noise: NoiseModel = "auto",
    episodes: IntArray | None = None,
    row_scale: FloatArray | None = None,
) -> EdgeTestTable:
    """Test every block against every column of ``y``, given all the other blocks (and ``given``).

    The whole table costs one factorisation of the full design, so it is the way to test more than
    one pair; :func:`partial_f_test` is the single-pair form and returns the same numbers.
    ``row_scale`` is the noise standard deviation of each row, up to a constant, when it is known to
    vary; both models are then fitted by weighted least squares.
    """
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    _check_noise(noise)
    targets = _as_columns(y)
    k = targets.shape[1]
    cols = [_as_columns(b) for b in blocks]
    if given is not None:
        cols.append(_as_columns(given))
    owner = np.repeat(np.arange(len(cols)), [c.shape[1] for c in cols])
    design, src = _expand(_standardise(np.column_stack(cols)), degree)
    if row_scale is not None:
        design = design / row_scale[:, None]
        targets = targets / row_scale[:, None]
    factor = _Design(design)
    stat = np.zeros((len(blocks), k))
    p = np.ones((len(blocks), k))
    dfs = np.zeros(len(blocks), dtype=np.int64)
    if factor.dof <= 0:  # no residual left to test against
        return EdgeTestTable(stat, p, dfs, np.array([False] * k, dtype=np.bool_))
    resid = targets - factor.basis @ (factor.basis.T @ targets)
    # Below this a residual is rounding, not noise: a mechanism fit exactly must not have its
    # rounding error compared with itself and called an edge.
    floor = np.maximum(1e-20 * np.sum(targets**2, axis=0), 1e-300)
    rss = np.sum(resid**2, axis=0)
    exact = rss <= floor
    rss = np.maximum(rss, floor)
    # Rounding error has patterns of its own, so an exact fit is also kept out of the serial test.
    dependent = _choose_dependent(noise, resid, factor.basis, episodes) & ~exact
    held_out = held_out_residuals(factor.basis, resid) if bool(dependent.any()) else resid
    for i in range(len(blocks)):
        mine = np.concatenate([[False], owner == i])
        added = factor.added_by(mine[src[:, 0] + 1] | mine[src[:, 1] + 1])
        dfs[i] = df = added.shape[1]
        if df == 0:  # the block adds no direction the others do not already span
            continue
        gain = added.T @ targets
        for j in range(k):
            if dependent[j]:
                cov, b = long_run_covariance(added * held_out[:, j : j + 1], n_tested=df)
                stat[i, j], p[i, j] = dependent_wald(gain[:, j], cov, b)
            else:
                # (n - p) rather than n: the small-sample form that tracks the exact F test. With a
                # second-order basis p is tens of columns, and the plain n * log(.) then overstates
                # evidence enough to add false edges at a few hundred rows.
                stat[i, j] = factor.dof * math.log1p(float(gain[:, j] @ gain[:, j]) / rss[j])
                p[i, j] = chi2_sf(float(stat[i, j]), df)
    return EdgeTestTable(stat, p, dfs, dependent)


def partial_f_test(
    x: FloatArray,
    rest: FloatArray,
    y: FloatArray,
    *,
    degree: int = 1,
    noise: NoiseModel = "auto",
    episodes: IntArray | None = None,
) -> EdgeTestResult:
    """Likelihood-ratio test that ``x`` (one column or a one-hot group) adds nothing to ``rest``.

    ``x`` is ``(n, k)``; a ``k``-column group is tested as one unit, which is how a categorical
    action is tested -- a per-level test would multiply the error rate and could split one real
    edge into several weak ones. ``degree=2`` expands both models to second order; the degrees of
    freedom are the rank the full model gains, so collinear or binary-squared columns cost nothing.
    ``noise`` and ``episodes`` (an episode id per row) are described in the module docstring.
    """
    table = partial_f_tests([x], y, degree=degree, given=rest, noise=noise, episodes=episodes)
    return table.result(0, 0)


# --------------------------------------------------------------------------------------------------
# Generalised covariance measure
# --------------------------------------------------------------------------------------------------
_PENALTIES = np.logspace(-5.0, 4.0, 19)
"""Candidate cosine penalties, relative to the basis's largest squared singular value. The top of
the grid removes the cosine part altogether, leaving the linear regression."""


def _block_folds(n: int, n_folds: int, seed: int) -> IntArray:
    """Fold labels in contiguous runs of rows, runs dealt to folds at random.

    Row-by-row folds would put each row's neighbours in its own training set, and on a trajectory a
    neighbour carries nearly the same noise: the regression would predict noise it should leave.
    """
    n_folds = min(max(n_folds, 2), n)
    runs = min(10 * n_folds, n)
    labels = np.random.default_rng(seed).permutation(runs) % n_folds
    return np.asarray(labels[np.arange(n) * runs // n], dtype=np.int64)


def _penalised_coef(
    gram: FloatArray, n: int, n_lin: int, n_cos: int, ridge: float | None
) -> FloatArray:
    """Coefficients of each target on ``[linear, cosine]``, read off the training Gram matrix.

    ``gram`` is ``D'D`` for ``D = [linear, cosine, targets]``: least squares on ``linear``, ridge on
    what ``cosine`` adds to it. ``ridge=None`` picks the penalty per target by generalised
    cross-validation. That is what keeps the covariance measure's level: 200 features at a fixed
    light penalty overfit both regressions, and the product of two regressions' errors is what the
    test statistic must not contain.
    """
    lin, cos, tgt = slice(0, n_lin), slice(n_lin, n_lin + n_cos), slice(n_lin + n_cos, None)
    pinv: FloatArray = np.asarray(np.linalg.pinv(gram[lin, lin], rcond=1e-12), dtype=np.float64)
    y_on_l = pinv @ gram[lin, tgt]
    if n_cos == 0:
        return y_on_l
    c_on_l = pinv @ gram[lin, cos]
    cc = gram[cos, cos] - gram[cos, lin] @ c_on_l
    cy = gram[cos, tgt] - gram[cos, lin] @ y_on_l
    yy = np.maximum(np.diag(gram[tgt, tgt] - gram[tgt, lin] @ y_on_l), 0.0)
    lam, vec = np.linalg.eigh(0.5 * (cc + cc.T))
    top = max(float(lam[-1]), 1e-300)
    live = lam > 1e-12 * top
    lam, vec = lam[live], vec[:, live]
    along = vec.T @ cy
    grid = _PENALTIES * top if ridge is None else np.array([ridge])
    shrink = lam[None, :] / (lam[None, :] + grid[:, None])  # (penalties, directions)
    explained = (1.0 - (1.0 - shrink) ** 2) @ (along**2 / lam[:, None])
    free = n - n_lin - shrink.sum(axis=1)
    gcv = np.maximum(yy[None, :] - explained, 0.0) / np.maximum(free, 1.0)[:, None] ** 2
    coef = vec @ (shrink[np.argmin(gcv, axis=0)].T * along / lam[:, None])
    return np.concatenate([y_on_l - c_on_l @ coef, coef])


def _cross_fit_residuals(
    rest: FloatArray,
    y: FloatArray,
    *,
    n_features: int,
    ridge: float | None,
    n_folds: int,
    seed: int,
) -> FloatArray:
    """Held-out residuals of every column of ``y`` regressed on ``rest``."""
    n = y.shape[0]
    z = _standardise(rest)
    design = np.column_stack([np.ones(n), z])
    n_lin = design.shape[1]
    if z.shape[1] and n_features:
        w, b = cosine_basis(z.shape[1], n_features, np.random.default_rng(seed))
        design = np.column_stack([design, cosine_map(z, w, b)])
    folds = _block_folds(n, n_folds, seed + 1)
    data = np.column_stack([design, y])
    held_out = [folds == fold for fold in np.unique(folds)]
    grams = [data[test].T @ data[test] for test in held_out]
    total = np.sum(grams, axis=0)  # each training Gram is this minus its own fold's
    resid = np.empty_like(y)
    for test, gram in zip(held_out, grams, strict=True):
        n_train = n - int(test.sum())
        coef = _penalised_coef(total - gram, n_train, n_lin, design.shape[1] - n_lin, ridge)
        resid[test] = y[test] - design[test] @ coef
    return resid


def gcm_tests(
    blocks: Sequence[FloatArray],
    y: FloatArray,
    *,
    given: FloatArray | None = None,
    n_features: int = 200,
    ridge: float | None = None,
    n_folds: int = 5,
    seed: int = 0,
    noise: NoiseModel = "auto",
    episodes: IntArray | None = None,
) -> EdgeTestTable:
    """:func:`gcm_test` for every block against every column of ``y``, given everything else.

    Costs one cross-fitted regression per block rather than one per pair.
    """
    _check_noise(noise)
    targets = _as_columns(y)
    n, k = targets.shape
    cols = [_as_columns(b) for b in blocks]
    extra = [] if given is None else [_as_columns(given)]
    fit = {"n_features": n_features, "ridge": ridge, "n_folds": n_folds, "seed": seed}
    stat = np.zeros((len(blocks), k))
    p = np.ones((len(blocks), k))
    dfs = np.zeros(len(blocks), dtype=np.int64)
    everything = np.column_stack([*cols, *extra])
    full_resid = _cross_fit_residuals(everything, targets, **fit)  # type: ignore[arg-type]
    dependent = _choose_dependent(noise, full_resid, None, episodes)
    for i, x in enumerate(cols):
        others = [c for h, c in enumerate(cols) if h != i] + extra
        rest = np.column_stack(others) if others else np.zeros((n, 0))
        resid = _cross_fit_residuals(rest, np.column_stack([targets, x]), **fit)  # type: ignore[arg-type]
        ry, rx = resid[:, :k], resid[:, k:]
        for j in range(k):
            prod = rx * ry[:, j : j + 1]
            total = prod.sum(axis=0)
            centred = prod - prod.mean(axis=0)
            cov = centred.T @ centred
            # A one-hot group's residual columns can be (near) collinear; test only the directions
            # that actually carry variation.
            lam, vec = np.linalg.eigh(cov)
            live = lam > 1e-10 * max(float(np.trace(cov)), 1e-300)
            df = int(np.sum(live))
            if df == 0:
                continue
            dfs[i] = max(int(dfs[i]), df)
            along = total @ vec[:, live]
            if dependent[j]:
                long_run, b = long_run_covariance(prod @ vec[:, live], n_tested=df)
                stat[i, j], p[i, j] = dependent_wald(along, long_run, b)
            else:
                stat[i, j] = float(np.sum(along**2 / lam[live]))
                p[i, j] = chi2_sf(float(stat[i, j]), df)
    return EdgeTestTable(stat, p, dfs, dependent)


def gcm_test(
    x: FloatArray,
    rest: FloatArray,
    y: FloatArray,
    *,
    n_features: int = 200,
    ridge: float | None = None,
    n_folds: int = 5,
    seed: int = 0,
    noise: NoiseModel = "auto",
    episodes: IntArray | None = None,
) -> EdgeTestResult:
    """Generalised covariance measure: residual correlation of ``y`` and ``x`` given ``rest``.

    Shah & Peters, *The hardness of conditional independence testing and the generalised
    covariance measure*, Annals of Statistics 2020. Regress ``y`` and each column of ``x`` on
    ``rest`` (least squares on ``rest`` plus a ridge on its random Fourier features, cross-fitted),
    multiply the residuals, and test that the product has mean zero -- a Wald statistic with ``k``
    degrees of freedom for a ``k``-column group. Valid when both regressions are consistent fast
    enough that the *product* of their errors vanishes, which is a much weaker requirement than
    either regression being right on its own, and the reason a misspecified mechanism does not turn
    straight into a false edge the way it does for a single regression comparison.

    ``ridge=None`` chooses the penalty by generalised cross-validation, per regression and fold.
    ``noise`` and ``episodes`` (an episode id per row) are described in the module docstring.
    """
    table = gcm_tests(
        [x],
        y,
        given=rest,
        n_features=n_features,
        ridge=ridge,
        n_folds=n_folds,
        seed=seed,
        noise=noise,
        episodes=episodes,
    )
    return table.result(0, 0)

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

Both p-values are chi-square tails (exact for one degree of freedom, Wilson-Hilferty beyond); the
likelihood ratio is scaled by the residual degrees of freedom ``n - p``, not ``n``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from causalrl._basis import centered_ridge, cosine_basis, cosine_map
from causalrl._stats import chi2_sf
from causalrl._typing import FloatArray

__all__ = ["EdgeTestResult", "chi2_sf", "gcm_test", "partial_f_test"]


@dataclass(frozen=True)
class EdgeTestResult:
    """One conditional-independence test of an input against an output."""

    statistic: float
    p_value: float


def _standardise(z: FloatArray) -> FloatArray:
    if z.shape[1] == 0:
        return z
    sd = z.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (z - z.mean(axis=0)) / sd


def _second_order(z: FloatArray) -> FloatArray:
    """``z``, its squares and its pairwise products (columns of a standardised ``z``)."""
    d = z.shape[1]
    cols = [z, z**2]
    cols.extend(z[:, i : i + 1] * z[:, i + 1 :] for i in range(d - 1))
    return np.column_stack(cols) if d else z


def _fit_rss(design: FloatArray, y: FloatArray) -> tuple[float, int]:
    """Residual sum of squares of least squares on ``design`` (plus intercept), and its rank."""
    full = np.column_stack([np.ones(design.shape[0]), design])
    coef, _, rank, _ = np.linalg.lstsq(full, y, rcond=None)
    resid = y - full @ coef
    return float(resid @ resid), int(rank)


def partial_f_test(
    x: FloatArray, rest: FloatArray, y: FloatArray, *, degree: int = 1
) -> EdgeTestResult:
    """Likelihood-ratio test that ``x`` (one column or a one-hot group) adds nothing to ``rest``.

    ``x`` is ``(n, k)``; a ``k``-column group is tested as one unit, which is how a categorical
    action is tested -- a per-level test would multiply the error rate and could split one real
    edge into several weak ones. ``degree=2`` expands both models to second order; the degrees of
    freedom are the rank the full model gains, so collinear or binary-squared columns cost nothing.
    """
    if degree not in (1, 2):
        raise ValueError("degree must be 1 or 2")
    n = y.shape[0]
    x = x[:, None] if x.ndim == 1 else x
    z = _standardise(np.column_stack([rest, x]))
    if degree == 2:
        k = rest.shape[1]
        reduced = _second_order(z[:, :k])
        full = _second_order(z)
    else:
        reduced = z[:, : rest.shape[1]]
        full = z
    rss0, rank0 = _fit_rss(reduced, y)
    rss1, rank1 = _fit_rss(full, y)
    df = rank1 - rank0
    if df <= 0 or rss0 <= 0.0 or n <= rank1:
        # x adds no direction, y is fit exactly without it, or there is no residual left to test.
        return EdgeTestResult(statistic=0.0, p_value=1.0)
    # (n - p) rather than n: the small-sample form that tracks the exact F test. With a
    # second-order basis p is tens of columns, and the plain n * log(.) then overstates evidence
    # enough to add false edges at a few hundred rows.
    stat = (n - rank1) * math.log(max(rss0, 1e-300) / max(rss1, 1e-300))
    return EdgeTestResult(statistic=stat, p_value=chi2_sf(stat, df))


def cosine_features(z: FloatArray, n_features: int, rng: np.random.Generator) -> FloatArray:
    """Random Fourier features of standardised ``z`` at four frequency scales.

    See :func:`causalrl._basis.cosine_basis` for why the scale cycles.
    """
    d = z.shape[1]
    if d == 0 or n_features == 0:
        return np.zeros((z.shape[0], 0))
    return cosine_map(z, *cosine_basis(d, n_features, rng))


def _ridge_fit_predict(
    train_x: FloatArray, train_y: FloatArray, test_x: FloatArray, ridge: float
) -> FloatArray:
    coef, intercept = centered_ridge(train_x, train_y, ridge)
    if coef.size == 0:
        return intercept * np.ones(test_x.shape[0], dtype=np.float64)
    return np.asarray(intercept + test_x @ coef, dtype=np.float64)


def _cross_fit_residuals(
    features: FloatArray, target: FloatArray, folds: NDArray[np.int64], ridge: float
) -> FloatArray:
    resid = np.empty_like(target)
    for fold in np.unique(folds):
        test = folds == fold
        train = ~test
        resid[test] = target[test] - _ridge_fit_predict(
            features[train], target[train], features[test], ridge
        )
    return resid


def gcm_test(
    x: FloatArray,
    rest: FloatArray,
    y: FloatArray,
    *,
    n_features: int = 200,
    ridge: float = 0.1,
    n_folds: int = 2,
    seed: int = 0,
) -> EdgeTestResult:
    """Generalised covariance measure: residual correlation of ``y`` and ``x`` given ``rest``.

    Shah & Peters, *The hardness of conditional independence testing and the generalised
    covariance measure*, Annals of Statistics 2020. Regress ``y`` and each column of ``x`` on
    ``rest`` (ridge on ``rest`` plus its random Fourier features, cross-fitted), multiply the
    residuals, and test that the product has mean zero -- a Wald statistic with ``k`` degrees of
    freedom for a ``k``-column group. Valid when both regressions are consistent fast enough that
    the *product* of their errors vanishes, which is a much weaker requirement than either
    regression being right on its own, and the reason a misspecified mechanism does not turn
    straight into a false edge the way it does for a single regression comparison.
    """
    n = y.shape[0]
    x = x[:, None] if x.ndim == 1 else x
    zr = _standardise(rest)
    feats = np.column_stack([zr, cosine_features(zr, n_features, np.random.default_rng(seed))])
    folds = np.random.default_rng(seed + 1).permutation(n) % n_folds
    ry = _cross_fit_residuals(feats, y, folds, ridge)
    rx = np.column_stack(
        [_cross_fit_residuals(feats, x[:, j], folds, ridge) for j in range(x.shape[1])]
    )
    prod = rx * ry[:, None]
    mean = prod.mean(axis=0)
    centred = prod - mean
    cov = centred.T @ centred / n
    # A one-hot group's residual columns can be (near) collinear; the pseudo-inverse and its rank
    # give the Wald statistic on the directions that actually carry variation.
    pinv: FloatArray = np.asarray(np.linalg.pinv(cov, rcond=1e-10), dtype=np.float64)
    df = int(np.linalg.matrix_rank(cov, tol=1e-10 * max(float(np.trace(cov)), 1e-300)))
    if df == 0:
        return EdgeTestResult(statistic=0.0, p_value=1.0)
    stat = float(n * mean @ pinv @ mean)
    return EdgeTestResult(statistic=stat, p_value=chi2_sf(stat, df))

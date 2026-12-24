"""Pure-numpy statistics helpers, so the core needs no scipy.

The inverse standard-normal CDF (confidence-interval critical values), the normal and chi-square
upper tails and the ``F`` tail (test p-values), and the Wald interval every point estimator reports.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from causalrl.bounds.partial import Interval

__all__ = ["chi2_sf", "f_sf", "norm_ppf", "normal_ci", "normal_sf"]

# Acklam's rational approximation to the inverse standard-normal CDF (relative error < 1.15e-9
# over the whole open interval). Peter J. Acklam, "An algorithm for computing the inverse normal
# cumulative distribution function" (2003). Standard published constants; no code is ported.
_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)


def norm_ppf(p: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
    """Inverse standard-normal CDF ``Phi^{-1}(p)`` for ``p`` in the open interval ``(0, 1)``.

    Accepts a scalar or array; returns the same shape. Used for two-sided confidence-interval
    critical values (e.g. ``norm_ppf(1 - alpha/2)``).
    """
    arr = np.asarray(p, dtype=float)
    scalar = arr.ndim == 0
    x = np.atleast_1d(arr)
    if np.any((x <= 0.0) | (x >= 1.0)):
        raise ValueError("norm_ppf requires 0 < p < 1")
    out = np.empty_like(x)
    plow, phigh = 0.02425, 1.0 - 0.02425

    lo = x < plow
    hi = x > phigh
    mid = ~(lo | hi)

    q = x[mid] - 0.5
    r = q * q
    num = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q
    den = ((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0
    out[mid] = num / den

    ql = np.sqrt(-2.0 * np.log(x[lo]))
    out[lo] = (((((_C[0] * ql + _C[1]) * ql + _C[2]) * ql + _C[3]) * ql + _C[4]) * ql + _C[5]) / (
        (((_D[0] * ql + _D[1]) * ql + _D[2]) * ql + _D[3]) * ql + 1.0
    )

    qh = np.sqrt(-2.0 * np.log(1.0 - x[hi]))
    out[hi] = -(((((_C[0] * qh + _C[1]) * qh + _C[2]) * qh + _C[3]) * qh + _C[4]) * qh + _C[5]) / (
        (((_D[0] * qh + _D[1]) * qh + _D[2]) * qh + _D[3]) * qh + 1.0
    )

    return float(out[0]) if scalar else out


def normal_ci(value: float, se: float, alpha: float) -> Interval:
    """The two-sided Wald interval ``value +/- z_{1 - alpha/2} * se``."""
    z = float(norm_ppf(1.0 - alpha / 2.0))
    return Interval(value - z * se, value + z * se)


def normal_sf(z: float) -> float:
    """``P(Z > z)`` for a standard normal, via :func:`math.erfc`."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def chi2_sf(x: float, df: int) -> float:
    """Upper tail ``P(chi2_df > x)``: exact for ``df == 1``, Wilson-Hilferty otherwise.

    ``(X / k) ** (1/3)`` is close to normal with mean ``1 - 2/(9k)`` and variance ``2/(9k)``; the
    approximation is accurate to about three decimals over the range that matters for a screening
    test, which keeps the core inside its dependency set rather than pulling in scipy for one tail.
    """
    if df <= 0 or x <= 0.0:
        return 1.0
    if df == 1:
        return math.erfc(math.sqrt(x / 2.0))
    k = float(df)
    z = ((x / k) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * k))) / math.sqrt(2.0 / (9.0 * k))
    return min(1.0, max(0.0, normal_sf(z)))


def _beta_fraction(x: float, a: float, b: float) -> float:
    """Continued fraction of the incomplete beta function, by the modified Lentz recurrence.

    Converges fast for ``x < (a + 1) / (a + b + 2)``; :func:`f_sf` uses the symmetry
    ``I_x(a, b) = 1 - I_{1-x}(b, a)`` to stay on that side.
    """
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        even = m * (b - m) * x / ((a + 2 * m - 1.0) * (a + 2 * m))
        odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1.0))
        for term in (even, odd):
            d = 1.0 + term * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + term / c
            c = c if abs(c) > tiny else tiny
            h *= c * d
        if abs(c * d - 1.0) < 1e-14:
            break
    return h


def f_sf(x: float, df1: int, df2: int) -> float:
    """Upper tail ``P(F_{df1, df2} > x)``, through the regularised incomplete beta function."""
    if x <= 0.0 or df1 <= 0 or df2 <= 0:
        return 1.0
    a, b = df2 / 2.0, df1 / 2.0
    w = df2 / (df2 + df1 * x)  # P(F > x) = I_w(a, b)
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(w) + b * math.log1p(-w)
    )
    front = math.exp(log_front)
    if w < (a + 1.0) / (a + b + 2.0):
        return min(1.0, front * _beta_fraction(w, a, b) / a)
    return min(1.0, max(0.0, 1.0 - front * _beta_fraction(1.0 - w, b, a) / b))

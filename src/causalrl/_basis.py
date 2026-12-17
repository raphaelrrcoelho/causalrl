"""Regression building blocks shared by the CI test and the dynamics model.

The conditional-independence test of :mod:`causalrl.discovery.ci_continuous` and the mechanisms of
:mod:`causalrl.dynamics.model` regress on the same random cosine basis with the same centred ridge;
one definition keeps the two from drifting apart.
"""

from __future__ import annotations

import math

import numpy as np

from causalrl._typing import FloatArray

__all__ = ["centered_ridge", "cosine_basis", "cosine_map", "one_hot"]


def one_hot(codes: object, n_levels: int) -> FloatArray:
    """``(n, n_levels)`` indicator matrix of integer ``codes``, dropping no level."""
    flat = np.asarray(codes, dtype=np.int64).reshape(-1)
    out = np.zeros((flat.size, n_levels), dtype=np.float64)
    out[np.arange(flat.size), flat] = 1.0
    return out


def cosine_basis(
    d: int, n_features: int, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Frequencies ``w`` ``(d, n_features)`` and phases ``b`` of a random cosine basis.

    The frequency scale cycles through ``(0.5, 1, 2, 4) / sqrt(d)``: one bandwidth is a bet on how
    fast the mechanism varies, and a wrong bet leaves structure in the residual. Cycling covers slow
    trends and fast oscillation with one basis.
    """
    scales = np.array([0.5, 1.0, 2.0, 4.0])[np.arange(n_features) % 4] / math.sqrt(d)
    w = rng.normal(size=(d, n_features)) * scales
    b = rng.uniform(0.0, 2.0 * math.pi, size=n_features)
    return np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64)


def cosine_map(z: FloatArray, w: FloatArray, b: FloatArray) -> FloatArray:
    """The random Fourier features ``sqrt(2/m) cos(z w + b)`` of (standardised) ``z``."""
    return math.sqrt(2.0 / w.shape[1]) * np.cos(z @ w + b)


def centered_ridge(x: FloatArray, y: FloatArray, ridge: float) -> tuple[FloatArray, float]:
    """``(coef, intercept)`` of a ridge fit with an unpenalised intercept (centred design).

    Solved with ``lstsq`` rather than ``solve``: OpenBLAS's threaded LU is pathologically slow on
    the small systems these callers solve thousands of times on many-core machines.
    """
    y0 = float(y.mean())
    if x.shape[1] == 0:
        return np.zeros(0, dtype=np.float64), y0
    mu = x.mean(axis=0)
    a = x - mu
    gram = a.T @ a + ridge * np.eye(a.shape[1])
    coef = np.asarray(np.linalg.lstsq(gram, a.T @ (y - y0), rcond=None)[0], dtype=np.float64)
    return coef, y0 - float(mu @ coef)

"""What every mechanism fitter shares: the result type, the fitter protocol, design helpers, the
held-out score, and the resampled-residual noise distribution."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple, Protocol, cast

import numpy as np
import torch
from torch.distributions import Distribution

from causalrl.scm.mechanisms import (
    Mechanism,
)

__all__ = [
    "EmpiricalNoise",
    "FittedMechanism",
    "MechanismFitter",
    "affine_mean_fn",
    "attach_residual",
    "design_matrix",
    "evaluate_holdout",
    "r2_score",
    "stack_parent_columns",
    "to_parent_tensors",
]

Tensor = torch.Tensor
_EMPTY_SIZE = torch.Size()  # type: ignore[reportPrivateImportUsage]  # avoids a B008 call-default


class FittedMechanism(NamedTuple):
    """A fitted structural equation plus what the fit does and does not license."""

    mechanism: Mechanism
    noise: Distribution
    invertible: bool
    score: float


class MechanismFitter(Protocol):
    """Fits ``V = f(parents, noise)`` for one node.

    A fitter reporting ``invertible=True`` should attach a ``residual(parent_values, value) ->
    Tensor`` closure to the returned mechanism (see :func:`attach_residual`), the way
    :class:`LinearGaussianFit`, :class:`ANMFit`, :class:`NeuralFit` and
    :class:`~causalrl.scm.continuous.bayesian_fit.BayesianLinearFit` all do. A fitter reporting
    ``invertible=False`` must instead attach a ``log_prob(parent_values, value) -> Tensor``
    closure, the way :class:`TabularCPT` and :class:`PoissonGLMFit` do: :func:`evaluate_holdout`
    requires one of the two to score a fitted mechanism out-of-sample, and raises a clear error
    naming which is missing rather than letting an opaque ``AttributeError`` escape from inside a
    user-supplied fitter.
    """

    def fit(self, parents: dict[str, np.ndarray], child: np.ndarray) -> FittedMechanism: ...


def design_matrix(parents: dict[str, np.ndarray], names: list[str], n: int) -> np.ndarray:
    """Column-stacked ``[1, parents...]`` design matrix."""
    columns = [np.ones(n)] + [np.asarray(parents[name], dtype=float) for name in names]
    return np.column_stack(columns)


def stack_parent_columns(parent_values: dict[str, Tensor], names: list[str], n: int) -> np.ndarray:
    """``(n, len(names))`` float block of the parent tensors, column order following ``names``.

    Shared by :func:`attach_residual`'s ``residual`` closure and :class:`ANMFit`'s ``mechanism``
    closure, which feed the same duck-typed ``predict(X)`` and so must agree exactly on dtype,
    column order, and the no-parent shape — an ``(n, 0)`` block, which ``np.column_stack`` cannot
    build from an empty list.
    """
    if not names:
        return np.zeros((n, 0))
    return np.column_stack(
        [parent_values[name].reshape(-1).numpy().astype(float) for name in names]
    )


def to_parent_tensors(parents: dict[str, np.ndarray], names: list[str]) -> dict[str, Tensor]:
    """The parent columns as float32 tensors, keyed by name — the numpy-to-torch direction of
    :func:`stack_parent_columns`.

    Shared by :func:`evaluate_holdout` and :class:`PoissonGLMFit`'s in-sample score, which feed the
    *same* ``log_prob`` closure: the two numbers are documented as comparable, which they only are
    if both sides enter at the same dtype.
    """
    return {
        name: torch.tensor(  # type: ignore[reportPrivateImportUsage]
            np.asarray(parents[name], dtype=float),
            dtype=torch.float32,  # type: ignore[reportPrivateImportUsage]
        )
        for name in names
    }


def affine_mean_fn(coefficients: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """``columns -> [1, columns] @ coefficients`` for an ``[intercept, *weights]`` vector.

    The mean map every linear structural equation inverts through :func:`attach_residual`, shared
    by :class:`LinearGaussianFit` (OLS coefficients) and
    :class:`~causalrl.scm.continuous.bayesian_fit.BayesianLinearFit` (posterior means) — the same
    affine map with a different estimator behind it.
    """

    def mean_fn(columns: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(columns)), columns]) @ coefficients

    return mean_fn


def r2_score(y: np.ndarray, predicted: np.ndarray) -> float:
    total = float(np.sum((y - y.mean()) ** 2))
    if total == 0.0:
        return 1.0
    return float(1.0 - np.sum((y - predicted) ** 2) / total)


def attach_residual(
    mechanism: Mechanism, names: list[str], mean_fn: Callable[[np.ndarray], np.ndarray]
) -> None:
    """Give an additive-noise mechanism its inverse map ``U = V - g(parents)``.

    This is what ``invertible=True`` buys: exact abduction by solving for the noise, instead of
    rejection sampling — which never matches continuous evidence. ``counterfactual_interval`` uses
    it for every invertible node in a query.
    """

    def residual(parent_values: dict[str, Tensor], value: Tensor) -> Tensor:
        flat = value.reshape(-1)
        columns = stack_parent_columns(parent_values, names, flat.shape[0])
        mean = torch.tensor(  # type: ignore[reportPrivateImportUsage]
            np.asarray(mean_fn(columns), dtype=float),
            dtype=torch.float32,  # type: ignore[reportPrivateImportUsage]
        )
        return flat - mean

    mechanism.residual = residual  # type: ignore[attr-defined]


def evaluate_holdout(
    fitted: FittedMechanism, parents: dict[str, np.ndarray], child: np.ndarray
) -> float:
    """Score the DEPLOYED (train-fitted) mechanism against data the fit never saw.

    One shared path for every family, dispatched on ``invertible`` rather than duplicated per
    family. Invertible (additive-noise) mechanisms recover their mean prediction via
    ``mechanism(parents, zeros)`` -- zero noise contributes nothing to an additive coupling -- and
    are scored by :func:`r2_score` against the held-out targets, the same metric as their in-sample
    ``score``. The non-invertible families (:class:`TabularCPT`, :class:`PoissonGLMFit`) have no
    residual to exploit, so they are scored via mean held-out log-likelihood through the
    ``log_prob`` closure attached at fit time, matching what each family's own ``fit`` already
    reports in-sample -- dispatch is on the ``invertible`` flag and the attached ``log_prob``, not
    a hardcoded type check, so this generalises to any future non-invertible family unchanged.
    Either way the result sits on the same scale as ``FittedMechanism.score``, so the two numbers
    are comparable.
    """
    names = sorted(parents)
    child_array = np.asarray(child, dtype=float)
    n = len(child_array)
    parent_tensors = to_parent_tensors(parents, names)
    if fitted.invertible:
        zeros = torch.zeros(n)  # type: ignore[reportPrivateImportUsage]
        with torch.no_grad():
            predicted = fitted.mechanism(parent_tensors, zeros)
        return r2_score(child_array, predicted.detach().numpy().astype(float))
    if not hasattr(fitted.mechanism, "log_prob"):
        raise AttributeError(
            f"evaluate_holdout: a non-invertible FittedMechanism (invertible=False) must attach "
            f"a log_prob(parent_values, value) -> Tensor closure to its mechanism, the way "
            f"TabularCPT.fit does (see MechanismFitter's docstring) -- "
            f"{type(fitted.mechanism).__name__} has no such attribute, so there is no way to "
            f"score its holdout fit."
        )
    child_tensor = torch.tensor(  # type: ignore[reportPrivateImportUsage]
        child_array,
        dtype=torch.float32,  # type: ignore[reportPrivateImportUsage]
    )
    # log_prob is attached dynamically (TabularCPT.fit), so it is unknown to the Mechanism
    # protocol -- cast rather than annotate, so the attribute access's inferred Unknown is fully
    # replaced instead of merely blended into "Tensor | Unknown" (which still poisons .mean()).
    log_prob = cast(
        "Callable[[dict[str, Tensor], Tensor], Tensor]",
        fitted.mechanism.log_prob,  # type: ignore[attr-defined]
    )
    with torch.no_grad():
        log_probs = log_prob(parent_tensors, child_tensor)
    return float(log_probs.mean())


class EmpiricalNoise(Distribution):
    """Resample a fitted residual vector — the ANM's exogenous distribution."""

    has_rsample = False

    def __init__(self, values: Tensor) -> None:
        super().__init__(validate_args=False)
        self.values = values

    def sample(self, sample_shape: torch.Size = _EMPTY_SIZE) -> Tensor:  # type: ignore[override]
        size = torch.Size(sample_shape)  # type: ignore[reportPrivateImportUsage]
        n = int(size.numel())
        index = torch.randint(0, self.values.shape[0], (n,))  # type: ignore[reportPrivateImportUsage]
        return self.values[index]

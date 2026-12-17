"""Fitters for continuous nodes: linear-Gaussian, additive noise with any regressor, MLP mean."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch.distributions import Normal

from causalrl._torch import private_cpu_rng
from causalrl.scm.fitters._base import (
    EmpiricalNoise,
    FittedMechanism,
    affine_mean_fn,
    attach_residual,
    design_matrix,
    r2_score,
    stack_parent_columns,
)
from causalrl.scm.mechanisms import (
    FunctionalMechanism,
    LinearGaussianMechanism,
    NeuralMechanism,
)

__all__ = ["ANMFit", "LinearGaussianFit", "NeuralFit"]

Tensor = torch.Tensor


class LinearGaussianFit:
    """Continuous node: closed-form OLS mean with Gaussian residual noise.

    The noise enters additively and is therefore recoverable from (parents, value), so
    counterfactuals at this node are identified — ``invertible=True``.
    """

    def fit(self, parents: dict[str, np.ndarray], child: np.ndarray) -> FittedMechanism:
        y = np.asarray(child, dtype=float)
        names = sorted(parents)
        design = design_matrix(parents, names, len(y))
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        predicted = design @ coefficients
        residual = y - predicted
        sigma = float(residual.std())
        weights = {name: float(coefficients[i + 1]) for i, name in enumerate(names)}
        mechanism = LinearGaussianMechanism(names, weights, bias=float(coefficients[0]))
        attach_residual(mechanism, names, affine_mean_fn(coefficients))
        return FittedMechanism(
            mechanism=mechanism,
            noise=Normal(0.0, max(sigma, 1e-6)),
            invertible=True,
            score=r2_score(y, predicted),
        )


class ANMFit:
    """Continuous node: additive noise model ``V = g(parents) + U`` for an arbitrary regressor.

    ``estimator`` is a factory returning a fresh object with ``fit(X, y)`` / ``predict(X)`` — the
    same duck-typed contract as ``GFormulaBackdoorAgent(outcome_model=...)``, so scikit-learn stays
    optional. The default is a dependency-free ridge on RBF features. ``U`` is drawn from the
    empirical residual distribution, and is recoverable from (parents, value) — ``invertible=True``.
    """

    def __init__(
        self, estimator: Callable[[], Any] | None = None, *, n_features: int = 32, seed: int = 0
    ) -> None:
        self._estimator = estimator
        self._n_features = n_features
        self._seed = seed

    def fit(self, parents: dict[str, np.ndarray], child: np.ndarray) -> FittedMechanism:
        y = np.asarray(child, dtype=float)
        names = sorted(parents)
        if not names:
            return LinearGaussianFit().fit({}, y)
        raw = np.column_stack([np.asarray(parents[name], dtype=float) for name in names])
        model = (
            self._estimator()
            if self._estimator is not None
            else _RBFRidge(self._n_features, self._seed)
        )
        model.fit(raw, y)
        predicted = np.asarray(model.predict(raw), dtype=float)
        residual = y - predicted
        residual_tensor = torch.tensor(residual, dtype=torch.float32)  # type: ignore[reportPrivateImportUsage]

        def mechanism(parent_values: dict[str, Tensor], noise: Tensor) -> Tensor:
            flat_noise = noise.reshape(-1)
            columns = stack_parent_columns(parent_values, names, flat_noise.shape[0])
            mean = torch.tensor(  # type: ignore[reportPrivateImportUsage]
                np.asarray(model.predict(columns), dtype=float),
                dtype=torch.float32,  # type: ignore[reportPrivateImportUsage]
            )
            return mean + flat_noise

        fitted_mechanism = FunctionalMechanism(names, mechanism)
        attach_residual(fitted_mechanism, names, lambda columns: model.predict(columns))
        return FittedMechanism(
            mechanism=fitted_mechanism,
            noise=EmpiricalNoise(residual_tensor),
            invertible=True,
            score=r2_score(y, predicted),
        )


class _RBFRidge:
    """Dependency-free ridge regression on random RBF features (the ANMFit default)."""

    def __init__(self, n_features: int, seed: int) -> None:
        self._n_features = n_features
        self._seed = seed

    def fit(self, x: np.ndarray, y: np.ndarray) -> _RBFRidge:
        rng = np.random.default_rng(self._seed)
        self._mean, self._scale = x.mean(axis=0), x.std(axis=0) + 1e-9
        standardized = (x - self._mean) / self._scale
        self._centers = rng.normal(size=(self._n_features, x.shape[1]))
        features = self._features(standardized)
        ridge = features.T @ features + 1e-3 * np.eye(features.shape[1])
        self._coefficients = np.linalg.solve(ridge, features.T @ y)
        return self

    def _features(self, standardized: np.ndarray) -> np.ndarray:
        squared = ((standardized[:, None, :] - self._centers[None, :, :]) ** 2).sum(axis=2)
        return np.column_stack([np.ones(len(standardized)), np.exp(-0.5 * squared)])

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._features((x - self._mean) / self._scale) @ self._coefficients


class NeuralFit:
    """Continuous node: ``V = net(parents) + U``, an MLP mean with Gaussian residual noise.

    Fires :class:`causalrl.scm.mechanisms.NeuralMechanism` — the neural causal model primitive.
    The noise head is additive, so the mechanism stays invertible and counterfactuals at this node
    remain identified; a general (non-additive) net would not.
    """

    def __init__(
        self, *, hidden: int = 32, epochs: int = 200, lr: float = 0.01, seed: int = 0
    ) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def fit(self, parents: dict[str, np.ndarray], child: np.ndarray) -> FittedMechanism:
        y = np.asarray(child, dtype=float)
        names = sorted(parents)
        if not names:
            return LinearGaussianFit().fit({}, y)
        x = torch.tensor(  # type: ignore[reportPrivateImportUsage]
            np.column_stack([np.asarray(parents[n], dtype=float) for n in names]),
            dtype=torch.float32,  # type: ignore[reportPrivateImportUsage]
        )
        target = torch.tensor(y, dtype=torch.float32)  # type: ignore[reportPrivateImportUsage]
        # Seed INSIDE a forked RNG: the fit stays deterministic for a given self.seed without
        # reseeding the caller's process-global stream, which would silently make every
        # subsequent torch draw in their program a function of when they happened to fit a
        # mechanism. See causalrl._torch.
        with private_cpu_rng(self.seed):
            net = torch.nn.Sequential(
                torch.nn.Linear(len(names), self.hidden),
                torch.nn.Tanh(),
                torch.nn.Linear(self.hidden, 1),
            )
            optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)
            for _ in range(self.epochs):
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(net(x).squeeze(-1), target)
                loss.backward()  # type: ignore[reportUnknownMemberType]
                optimizer.step()  # type: ignore[reportUnknownMemberType]
        # Fitting is done: freeze the net so every later call (mechanism(...), residual(...),
        # forward sampling through StructuralCausalModel._evaluate) returns a plain tensor
        # instead of silently re-building a live autograd graph through the trained weights.
        for parameter in net.parameters():
            parameter.requires_grad_(False)
        predicted = net(x).squeeze(-1)
        residual = target - predicted
        sigma = float(residual.std())

        # NeuralMechanism concatenates [parents..., noise]; wrap so the noise stays additive.
        mechanism = NeuralMechanism(names, _AdditiveHead(net))

        def mean_fn(columns: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                batch = torch.tensor(columns, dtype=torch.float32)  # type: ignore[reportPrivateImportUsage]
                return net(batch).squeeze(-1).numpy()

        attach_residual(mechanism, names, mean_fn)
        return FittedMechanism(
            mechanism=mechanism,
            noise=Normal(0.0, max(sigma, 1e-6)),
            invertible=True,
            score=r2_score(y, predicted.detach().numpy()),
        )


class _AdditiveHead(torch.nn.Module):
    """Split ``NeuralMechanism``'s ``[parents, noise]`` input into ``net(parents) + noise``."""

    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, columns: Tensor) -> Tensor:
        parents, noise = columns[:, :-1], columns[:, -1:]
        return self.net(parents) + noise

"""Back-door agents with a fitted outcome model: RBF ridge on one continuous confounder, and the
multivariate g-formula (a per-action ridge T-learner) over many mixed-type covariates."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import numpy as np

from causalrl.agents._common import greedy_action
from causalrl.agents.backdoor._strata import context_key
from causalrl.agents.base import BatchAgent
from causalrl.estimate.nuisance import RidgeRegressor
from causalrl.graphs.causal_graph import CausalGraph
from causalrl.identification.criteria import backdoor_adjustment_set

__all__ = ["FunctionApproxBackdoorAgent", "GFormulaBackdoorAgent"]


def _rbf_features(z: np.ndarray, centers: np.ndarray, bandwidth: float) -> np.ndarray:
    """Design matrix ``[1, exp(-(z - c_k)^2 / (2 bandwidth^2))]`` for RBF ridge regression."""
    z = np.asarray(z, dtype=float).reshape(-1, 1)
    phi = np.exp(-((z - centers.reshape(1, -1)) ** 2) / (2.0 * bandwidth**2))
    return np.hstack([np.ones((z.shape[0], 1)), phi])


class FunctionApproxBackdoorAgent(BatchAgent):
    """Function-approximation back-door: fit ``qhat(a, z)`` by ridge regression on RBF features of a
    CONTINUOUS confounder, then back-door-adjust by Monte-Carlo integrating ``qhat(a, .)`` over the
    observed confounder sample, and ship the argmax. Carries the deconfounding recipe past the
    tabular regime to a learned continuous estimator.

    The single continuous confounder is read from ``graph`` via
    :func:`~causalrl.backdoor_adjustment_set`. Fit on columnar
    ``{confounder, treatment, outcome}`` via :meth:`fit`.

    The fitted ``qhat(a, .)`` is kept, so :meth:`act` evaluates it at the observed ``z`` and returns
    ``argmax_a qhat(a, z)`` — the same model the back-door integral averages, read per unit instead
    of summed away. A thin reward bump can make an arm interventionally *worse* on average and still
    optimal inside the bump; only a contextual policy can play it there.
    """

    def __init__(
        self,
        n_actions: int,
        *,
        graph: CausalGraph,
        treatment: str = "A",
        outcome: str = "Y",
        n_centers: int = 12,
        bandwidth: float = 0.08,
        ridge: float = 1e-2,
    ) -> None:
        adjustment = sorted(backdoor_adjustment_set(graph, treatment, outcome))
        if len(adjustment) != 1:
            raise ValueError(
                "FunctionApproxBackdoorAgent supports a single continuous confounder; "
                f"graph gives adjustment set {adjustment}"
            )
        self.n_actions = n_actions
        self.treatment = treatment
        self.outcome = outcome
        self.confounder = adjustment[0]
        self.n_centers = n_centers
        self.bandwidth = bandwidth
        self.ridge = ridge
        self._best_action = 0
        self.values: list[float] = [0.0] * n_actions
        self._centers: np.ndarray = np.zeros(0)
        self._weights: list[np.ndarray | None] = [None] * n_actions

    def fit(self, data: Mapping[str, np.ndarray]) -> FunctionApproxBackdoorAgent:
        """Fit the per-action RBF-ridge outcome model, cache it for :meth:`act`, and select the
        back-door-adjusted (marginal) argmax. Returns ``self``."""
        z = np.asarray(data[self.confounder], dtype=float)
        a = np.asarray(data[self.treatment])
        y = np.asarray(data[self.outcome], dtype=float)
        self._centers = np.linspace(float(z.min()), float(z.max()), self.n_centers)
        self._weights = [
            self._fit_action_weights(action, z, a, y) for action in range(self.n_actions)
        ]
        # The back-door value is qhat(a, .) Monte-Carlo integrated over the observed confounder.
        self.values = list(self._action_values(_rbf_features(z, self._centers, self.bandwidth)))
        self._best_action = greedy_action(self.values)
        return self

    def _fit_action_weights(
        self, action: int, z: np.ndarray, a: np.ndarray, y: np.ndarray
    ) -> np.ndarray | None:
        """Ridge weights of ``qhat(action, .)`` over the RBF design, fit on that action's rows
        (``None`` when the action is never played)."""
        mask = a == action
        if not mask.any():
            return None
        phi = _rbf_features(z[mask], self._centers, self.bandwidth)
        gram = phi.T @ phi + self.ridge * np.eye(phi.shape[1])
        return np.linalg.solve(gram, phi.T @ y[mask])

    def _action_values(self, phi: np.ndarray) -> list[float]:
        """Each action's mean ``qhat(a, .)`` over the design rows ``phi``.

        Over the whole confounder sample this is the back-door-adjusted value ``E[Y | do(a)]``;
        over a single row it is the per-unit ``qhat(a, z)``. A never-played action scores 0.0, as
        in the back-door formula.
        """
        return [0.0 if w is None else float((phi @ w).mean()) for w in self._weights]

    def act(self, observation: dict[str, Any]) -> int:
        """Contextual policy ``argmax_a qhat(a, z)`` at the confounder value in ``observation``
        (supplied by name, e.g. ``{"Z": 0.85}``).

        This is the fitted outcome model read at one point rather than integrated over the sample,
        so the arm an interventional *average* rejects can still be played where it wins. Without
        the confounder in ``observation`` (or before :meth:`fit`) the marginal decision
        ``argmax_a E[Y | do(a)]`` is returned.
        """
        if self._centers.size == 0 or self.confounder not in observation:
            return int(self._best_action)
        z = np.asarray([float(observation[self.confounder])], dtype=float)
        at_z = self._action_values(_rbf_features(z, self._centers, self.bandwidth))
        return greedy_action(at_z)


def _standardization(fit_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column mean and (floored) std of ``fit_x`` — the ridge conditioning, returned as statistics
    rather than applied in place, so a fitted model can rescale a NEW row exactly as it was fit."""
    return np.asarray(fit_x.mean(axis=0)), np.asarray(fit_x.std(axis=0)) + 1e-8


class _OutcomeModel(Protocol):
    """Duck type of a fitted per-action outcome model: sklearn-style ``predict(X) -> yhat``."""

    def predict(self, x: np.ndarray, /) -> Any: ...


class _StandardizedRidge:
    """One action's :class:`~causalrl.estimate.nuisance.RidgeRegressor` on standardized covariates,
    keeping the standardization it was fit under. Carrying the statistics is what makes the fit
    reusable at prediction time -- the reason the g-formula agent can score an unseen covariate row
    instead of only its training sample."""

    def __init__(self, x: np.ndarray, y: np.ndarray, ridge: float) -> None:
        self.mean, self.std = _standardization(x)
        self._ridge = RidgeRegressor(alpha=ridge).fit((x - self.mean) / self.std, y)

    def predict(self, x: np.ndarray, /) -> np.ndarray:
        return self._ridge.predict((np.asarray(x, dtype=float) - self.mean) / self.std)


def _predict(model: _OutcomeModel | None, x: np.ndarray) -> np.ndarray | None:
    """``Ehat_a(x)`` for a fitted action model; ``None`` propagates (action never played)."""
    return None if model is None else np.asarray(model.predict(x), dtype=float)


def _mean_prediction(model: _OutcomeModel | None, x: np.ndarray) -> float:
    """``mean_i Ehat_a(x_i)`` — the g-formula standardization over a covariate sample, or the
    single-unit prediction when ``x`` is one row. 0.0 for a never-played action."""
    predictions = _predict(model, x)
    return float(predictions.mean()) if predictions is not None else 0.0


class GFormulaBackdoorAgent(BatchAgent):
    """Multivariate g-formula (standardization) back-door for many, mixed-type covariates.

    Fits a per-action outcome model ``Ehat_a[Y | X]`` over ALL covariates X (a T-learner), then
    standardizes ``E[Y | do(a)] = mean_i Ehat_a(X_i)`` and ships the argmax. This is the strategy
    for the realistic confounding of real datasets, where per-stratum adjustment degenerates (each
    stratum has ~1 row) and a single-confounder RBF is too narrow. The default outcome model is a
    numpy ridge over ``[1, standardized X]`` (dependency-free); pass ``outcome_model`` — a factory
    returning a fresh sklearn-style estimator (``fit``/``predict``) — for a flexible offline model.

    :meth:`fit` keeps the per-action models, so :meth:`act` is the *policy the T-learner already
    implies*: ``argmax_a Ehat_a(x)``, whose sign for a binary treatment is exactly the sign of
    :meth:`cate`. That is the same CATE-to-policy conversion
    :func:`~causalrl.interop.econml.policy_from_econml_cate` performs for a third-party estimator.
    """

    def __init__(
        self,
        n_actions: int,
        *,
        covariates: Sequence[str],
        treatment: str = "A",
        outcome: str = "Y",
        outcome_model: Callable[[], Any] | None = None,
        ridge: float = 1.0,
    ) -> None:
        self.n_actions = n_actions
        self.covariates = tuple(covariates)
        self.treatment = treatment
        self.outcome = outcome
        self._outcome_model = outcome_model
        self.ridge = ridge
        self._best_action = 0
        self.values: list[float] = [0.0] * n_actions
        self._models: list[_OutcomeModel | None] = [None] * n_actions

    def fit(self, data: Mapping[str, np.ndarray]) -> GFormulaBackdoorAgent:
        """Fit the per-action outcome models, keep them for the contextual :meth:`act`, standardize
        to ``E[Y|do(a)]``, and select the marginal argmax."""
        covariate_matrix = self._covariate_matrix(data)
        treatment = np.asarray(data[self.treatment])
        outcome = np.asarray(data[self.outcome], dtype=float)
        self._models = self._fit_action_models(covariate_matrix, treatment, outcome)
        self.values = [_mean_prediction(model, covariate_matrix) for model in self._models]
        self._best_action = greedy_action(self.values)
        return self

    def _covariate_matrix(self, data: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([np.asarray(data[c], dtype=float) for c in self.covariates])

    def _fit_action_models(
        self, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray
    ) -> list[_OutcomeModel | None]:
        """Fit one outcome model per action on that action's rows (``None`` if never played)."""
        return [self._fit_action_model(a, x, treatment, outcome) for a in range(self.n_actions)]

    def _fit_action_model(
        self, action: int, x: np.ndarray, treatment: np.ndarray, outcome: np.ndarray
    ) -> _OutcomeModel | None:
        mask = treatment == action
        if not mask.any():
            return None
        x_a, y_a = x[mask], outcome[mask]
        if self._outcome_model is not None:
            model = self._outcome_model()
            model.fit(x_a, y_a)
            return model
        return _StandardizedRidge(x_a, y_a, self.ridge)

    def cate(self, data: Mapping[str, np.ndarray]) -> np.ndarray:
        """Per-unit CATE ``Ehat_1(X_i) - Ehat_0(X_i)`` for each row of ``data`` (the T-learner
        individual-effect estimate; binary treatment). ``data`` carries the covariates plus the
        observed ``treatment``/``outcome`` the per-action models are fit on."""
        if self.n_actions != 2:
            raise ValueError("cate is defined only for a binary treatment")
        x = self._covariate_matrix(data)
        treatment = np.asarray(data[self.treatment])
        outcome = np.asarray(data[self.outcome], dtype=float)
        models = self._fit_action_models(x, treatment, outcome)
        mu0, mu1 = _predict(models[0], x), _predict(models[1], x)
        if mu0 is None or mu1 is None:
            raise ValueError("both treatment arms must appear in the data to estimate CATE")
        return mu1 - mu0

    @property
    def contrast(self) -> float:
        """``E[Y|do(1)] - E[Y|do(0)]`` (the ATE) for a binary treatment."""
        if self.n_actions != 2:
            raise ValueError("contrast is defined only for a binary treatment")
        return self.values[1] - self.values[0]

    def act(self, observation: dict[str, Any]) -> int:
        """Contextual policy ``argmax_a Ehat_a(x)`` at the covariates in ``observation`` (supplied
        by name, e.g. ``{"age": 42, "smoke": 1}``).

        For a binary treatment this is exactly the sign of :meth:`cate` at that row — the per-unit
        decision the T-learner already estimates, shipped instead of discarded. With none of
        :attr:`covariates` in ``observation`` (or before :meth:`fit`) the marginal decision
        ``argmax_a E[Y | do(a)]`` is returned; a partial covariate vector raises rather than
        silently answering a different query.
        """
        key = context_key(observation, self.covariates)
        if key is None or all(model is None for model in self._models):
            return int(self._best_action)
        x = np.asarray([[float(value) for value in key]], dtype=float)
        return greedy_action([_mean_prediction(m, x) for m in self._models])

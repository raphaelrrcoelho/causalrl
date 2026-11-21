"""An additive-noise dynamics model fitted on a dynamics graph: predict, abduct, counterfactual.

Each output gets its own mechanism, reading only its graph parents::

    s'_k = f_k(pa_k) + e_k,        r = g(pa_r) + e_r,

with ``f_k`` a ridge regression on the parents (linear, or random Fourier features for a nonlinear
mechanism) and the noise ``e_k`` independent of the parents. Under that additive-noise assumption
the noise of a logged transition is *recoverable* -- ``e_k = s'_k - f_k(pa_k)`` -- which is Pearl's
abduction step, and replaying the same noise under a different action is the counterfactual
``s'_k(a')``. That is what :meth:`AdditiveNoiseDynamics.counterfactual` computes and what
:func:`causalrl.augment.counterfactual_actions` turns into extra training data.

The counterfactual is only as good as two things the model cannot check on its own: the graph (a
missing parent leaks its effect into ``e_k``, which is then wrongly held fixed) and the additive
form (a heteroscedastic or non-invertible mechanism has no unique noise to recover). The fitted
model therefore reports a cross-fitted held-out ``R^2`` per output in :attr:`fidelity`, so a caller
can refuse to augment through a mechanism the data does not support.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from causalrl.dynamics.graph import REWARD, DynamicsGraph, next_name
from causalrl.dynamics.transitions import FactoredTransitions, FloatArray, IntArray

__all__ = ["AdditiveNoiseDynamics", "fit_dynamics_model"]


@dataclass(frozen=True)
class _Mechanism:
    parents: tuple[str, ...]
    mu: FloatArray
    sd: FloatArray
    w: FloatArray | None
    b: FloatArray | None
    coef: FloatArray
    intercept: float

    def features(self, z: FloatArray) -> FloatArray:
        zs = (z - self.mu) / self.sd
        if self.w is None or self.b is None:
            return zs
        m = self.w.shape[1]
        return np.column_stack([zs, math.sqrt(2.0 / m) * np.cos(zs @ self.w + self.b)])

    def predict(self, z: FloatArray) -> FloatArray:
        if z.shape[1] == 0:
            return self.intercept * np.ones(z.shape[0], dtype=np.float64)
        return np.asarray(self.intercept + self.features(z) @ self.coef, dtype=np.float64)


def _fit_mechanism(
    parents: tuple[str, ...],
    z: FloatArray,
    y: FloatArray,
    *,
    features: str,
    ridge: float,
    n_features: int,
    rng: np.random.Generator,
) -> _Mechanism:
    d = z.shape[1]
    if d == 0:
        return _Mechanism(
            parents, np.zeros(0), np.ones(0), None, None, np.zeros(0), float(y.mean())
        )
    mu = z.mean(axis=0)
    sd = z.std(axis=0)
    sd[sd < 1e-12] = 1.0
    w: FloatArray | None = None
    b: FloatArray | None = None
    if features == "rff":
        # Same four-scale frequency cycle as the GCM test (see independence.cosine_features).
        scales = np.array([0.5, 1.0, 2.0, 4.0])[np.arange(n_features) % 4] / math.sqrt(d)
        w = rng.normal(size=(d, n_features)) * scales
        b = rng.uniform(0.0, 2.0 * math.pi, size=n_features)
    proto = _Mechanism(parents, mu, sd, w, b, np.zeros(0), 0.0)
    phi = proto.features(z)
    y0 = float(y.mean())
    phi_mu = phi.mean(axis=0)
    phic = phi - phi_mu
    coef: FloatArray = np.asarray(
        np.linalg.solve(phic.T @ phic + ridge * np.eye(phi.shape[1]), phic.T @ (y - y0)),
        dtype=np.float64,
    )
    return _Mechanism(parents, mu, sd, w, b, coef, y0 - float(phi_mu @ coef))


@dataclass(frozen=True)
class AdditiveNoiseDynamics:
    """Per-output additive-noise mechanisms on a :class:`DynamicsGraph`.

    Build with :func:`fit_dynamics_model`. ``fidelity`` maps each output to its cross-fitted
    held-out ``R^2`` (``nan`` for an output with no parents, which has nothing to explain);
    ``residuals`` keeps the in-sample noise per output so :meth:`sample` can bootstrap it.
    """

    graph: DynamicsGraph
    mechanisms: Mapping[str, _Mechanism]
    fidelity: Mapping[str, float]
    residuals: Mapping[str, FloatArray]
    discrete: bool
    n_actions: int | None

    # ------------------------------------------------------------------ inputs

    def _inputs(self, states: FloatArray, actions: IntArray | FloatArray) -> dict[str, FloatArray]:
        cols = {name: states[:, i] for i, name in enumerate(self.graph.state_names)}
        a = np.asarray(actions)
        if self.discrete:
            # A categorical parent enters as its full one-hot block (handled in _design).
            cols[self.graph.action_names[0]] = a.astype(np.float64).reshape(-1)
        else:
            a2 = a.reshape(a.shape[0], -1).astype(np.float64)
            for j, name in enumerate(self.graph.action_names):
                cols[name] = a2[:, j]
        return cols

    def _design(self, parents: tuple[str, ...], cols: Mapping[str, FloatArray]) -> FloatArray:
        n = next(iter(cols.values())).shape[0]
        blocks: list[FloatArray] = []
        for p in parents:
            if self.discrete and p == self.graph.action_names[0]:
                assert self.n_actions is not None
                codes = cols[p].astype(np.int64)
                onehot = np.zeros((n, self.n_actions))
                onehot[np.arange(n), codes] = 1.0
                blocks.append(onehot)
            else:
                blocks.append(cols[p][:, None])
        return np.column_stack(blocks) if blocks else np.zeros((n, 0))

    # ------------------------------------------------------------------ queries

    def predict(
        self, states: FloatArray, actions: IntArray | FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Mean next state ``(n, d_s)`` and mean reward ``(n,)``."""
        states = np.atleast_2d(np.asarray(states, dtype=np.float64))
        cols = self._inputs(states, actions)
        nxt = np.column_stack(
            [
                self.mechanisms[next_name(s)].predict(
                    self._design(self.mechanisms[next_name(s)].parents, cols)
                )
                for s in self.graph.state_names
            ]
        )
        mech_r = self.mechanisms[REWARD]
        return nxt, mech_r.predict(self._design(mech_r.parents, cols))

    def abduct(self, data: FactoredTransitions) -> tuple[FloatArray, FloatArray]:
        """The noise of each logged transition: ``(n, d_s)`` for the state, ``(n,)`` for reward."""
        mean_next, mean_r = self.predict(data.states, data.actions)
        return data.next_states - mean_next, data.rewards - mean_r

    def counterfactual(
        self, data: FactoredTransitions, actions: IntArray | FloatArray
    ) -> FactoredTransitions:
        """Each logged transition replayed with its own noise but the action ``actions[i]``.

        ``dones`` are carried over unchanged: termination is treated as independent of the action,
        which holds for time-limit truncation and fails for an action that can end the episode.
        """
        e_next, e_r = self.abduct(data)
        cf_next, cf_r = self.predict(data.states, actions)
        cf_actions: IntArray | FloatArray
        if self.discrete:
            cf_actions = np.asarray(actions, dtype=np.int64)
        else:
            cf_actions = np.asarray(actions, dtype=np.float64)
        return FactoredTransitions(
            states=data.states,
            actions=cf_actions,
            rewards=cf_r + e_r,
            next_states=cf_next + e_next,
            dones=data.dones,
            state_names=data.state_names,
            action_names=data.action_names,
            n_actions=data.n_actions,
        )

    def sample(
        self,
        states: FloatArray,
        actions: IntArray | FloatArray,
        rng: np.random.Generator | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """A model rollout step: the mean plus noise resampled from each output's residuals."""
        rng = rng or np.random.default_rng()
        mean_next, mean_r = self.predict(states, actions)
        n = mean_next.shape[0]
        noise = np.column_stack(
            [rng.choice(self.residuals[next_name(s)], size=n) for s in self.graph.state_names]
        )
        return mean_next + noise, mean_r + rng.choice(self.residuals[REWARD], size=n)

    def poorly_fit(self, min_r2: float) -> tuple[str, ...]:
        """Outputs whose held-out ``R^2`` is below ``min_r2`` (outputs with no parents excluded)."""
        return tuple(k for k, v in self.fidelity.items() if not math.isnan(v) and v < min_r2)


def fit_dynamics_model(
    data: FactoredTransitions,
    graph: DynamicsGraph,
    *,
    features: Literal["linear", "rff"] = "linear",
    ridge: float = 1e-3,
    n_features: int = 100,
    n_folds: int = 2,
    seed: int = 0,
) -> AdditiveNoiseDynamics:
    """Fit one additive-noise mechanism per output, reading only that output's graph parents.

    ``features="linear"`` is ridge on the standardised parents (a discrete action as its one-hot
    block); ``"rff"`` adds ``n_features`` random Fourier features for a nonlinear mechanism.
    ``fidelity`` is cross-fitted over ``n_folds`` folds; the returned mechanisms use all the data.
    """
    if graph.state_names != data.state_names or graph.action_names != data.action_names:
        raise ValueError("graph and data name different state/action coordinates")
    if features not in ("linear", "rff"):
        raise ValueError(f"unknown features {features!r}; use 'linear' or 'rff'")
    shell = AdditiveNoiseDynamics(graph, {}, {}, {}, data.discrete, data.n_actions)
    cols = shell._inputs(data.states, data.actions)  # pyright: ignore[reportPrivateUsage]
    targets: dict[str, FloatArray] = {
        next_name(s): data.next_states[:, i] for i, s in enumerate(data.state_names)
    }
    targets[REWARD] = data.rewards
    rng = np.random.default_rng(seed)
    folds = np.random.default_rng(seed + 1).permutation(len(data)) % max(n_folds, 2)

    mechanisms: dict[str, _Mechanism] = {}
    fidelity: dict[str, float] = {}
    residuals: dict[str, FloatArray] = {}
    for out, y in targets.items():
        parents = tuple(p for p in graph.inputs if p in graph.parents[out])
        z = shell._design(parents, cols)  # pyright: ignore[reportPrivateUsage]
        kwargs = {"features": features, "ridge": ridge, "n_features": n_features}
        mech = _fit_mechanism(parents, z, y, rng=np.random.default_rng(seed), **kwargs)  # type: ignore[arg-type]
        mechanisms[out] = mech
        residuals[out] = y - mech.predict(z)
        if not parents:
            fidelity[out] = math.nan
            continue
        held: NDArray[np.float64] = np.empty_like(y)
        for k in range(max(n_folds, 2)):
            test = folds == k
            m = _fit_mechanism(parents, z[~test], y[~test], rng=rng, **kwargs)  # type: ignore[arg-type]
            held[test] = m.predict(z[test])
        var = float(np.var(y))
        fidelity[out] = 1.0 - float(np.mean((y - held) ** 2)) / var if var > 0 else math.nan
    return AdditiveNoiseDynamics(
        graph, mechanisms, fidelity, residuals, data.discrete, data.n_actions
    )

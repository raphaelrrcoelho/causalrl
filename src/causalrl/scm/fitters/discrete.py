"""Fitters for discrete nodes: a conditional probability table, and a Poisson GLM for counts."""

from __future__ import annotations

import numpy as np
import torch
from torch.distributions import Uniform

from causalrl.scm.fitters._base import (
    FittedMechanism,
    design_matrix,
    to_parent_tensors,
)
from causalrl.scm.mechanisms import (
    FunctionalMechanism,
)

__all__ = ["PoissonGLMFit", "TabularCPT"]

Tensor = torch.Tensor

_MAX_CPT_ROWS = 100_000
"""Largest conditional probability table :class:`TabularCPT` will build, in rows.

One row per parent configuration, so the count is the PRODUCT of the parents' cardinalities and
grows explosively with a continuous parent (which contributes one level per distinct observed
value). 100k rows is already far more than any sample can populate: fitting one means most rows
are pure Laplace prior, and the table has stopped being a conditional distribution and become a
nearest-neighbour memoriser of the training rows.
"""


_MAX_POISSON_CELLS = 25_000_000
"""Largest ``(n, cap + 1)`` inverse-CDF support table :class:`PoissonGLMFit`'s sampler will build,
counted in CELLS (``n * (cap + 1)``), not columns.

Unlike :data:`_MAX_CPT_ROWS` (a fit-time cost independent of ``n``), this table is rebuilt on
EVERY ``mechanism()`` call and its cost is the PRODUCT of the batch size ``n`` and the per-row
support width ``cap + 1`` (``cap = max(20, ceil(lam_max + 10*sqrt(lam_max)))``, ``lam_max`` a BATCH
max). Bounding either factor alone misses the other: an unstable upstream mechanism (e.g. a
lag-unrolled chain whose coefficients amplify rather than decay) can push ``lambda`` into the tens
of thousands at a modest ``n``, but equally an ORDINARY ``lambda`` (``cap`` as small as 20-50, real
binned point-process data) at a large enough ``n`` (a ``see()`` rollout is commonly 10,000-40,000,
and nothing stops a caller from asking for more) blows the same budget with no runaway rate at all
-- a column-only cap cannot see that second case. 25M cells is ~100MB per float32 buffer; three
such buffers are live at once inside ``mechanism()`` (``log_pmf``, its ``.exp()``, and ``cum``)
plus a same-shaped bool comparison, so ~300-400MB peak -- comfortably safe on a modest machine,
with 25x headroom over ordinary point-process data's shape (``lambda`` ~0-10, ``cap`` ~20-50,
``n=20,000`` needs ~1M cells).
"""


class TabularCPT:
    """Discrete node: a Laplace-smoothed conditional probability table, sampled by inverse CDF.

    The mechanism is ``V = F^-1(U | parents)`` with ``U ~ Uniform(0, 1)``. That construction is
    one of many couplings reproducing the same ``P(V | parents)``, and the data cannot
    distinguish them — hence ``invertible=False``, which makes counterfactuals at this node an
    interval rather than a point.

    **Every parent is discretised by its distinct observed values**, and the table holds one row
    per parent configuration — the product of those cardinalities. So this family fits a discrete
    node with *discrete* parents. A continuous parent contributes one level per observed value and
    the product explodes: the commonest real-data shape, a binary treatment with two continuous
    confounders at n=800, already asks for 409,600 rows. ``fit`` therefore raises ``ValueError``
    above :data:`_MAX_CPT_ROWS` rather than exhausting memory, or (where it fits) silently
    becoming a nearest-neighbour memoriser of the training rows. Pass a continuous family for that
    node instead — ``fit_scm(..., families={"A": ANMFit()})``.

    ``alpha`` is the Laplace pseudo-count and must be positive: at ``alpha=0`` an unobserved parent
    configuration would give an all-zero count row and every draw there would silently be the
    smallest level.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0.0:
            raise ValueError(
                f"TabularCPT(alpha={alpha}) must be positive: a non-positive pseudo-count leaves "
                "an unobserved parent configuration with an all-zero count row, whose 0/0 "
                "normalisation makes every draw there the smallest level rather than a draw from "
                "any distribution. Use a small alpha (e.g. 1e-6) for near-maximum-likelihood."
            )
        self.alpha = alpha

    def fit(self, parents: dict[str, np.ndarray], child: np.ndarray) -> FittedMechanism:
        values = np.unique(child)
        parent_names = sorted(parents)
        levels = {name: np.unique(parents[name]) for name in parent_names}
        strides: list[int] = []
        size = 1
        for name in parent_names:
            strides.append(size)
            size *= len(levels[name])
        if size > _MAX_CPT_ROWS:
            cardinalities = ", ".join(f"{name}={len(levels[name])}" for name in parent_names)
            raise ValueError(
                f"TabularCPT would need {size} rows -- one per parent configuration, the product "
                f"of the parents' distinct observed values ({cardinalities}) -- above the "
                f"_MAX_CPT_ROWS={_MAX_CPT_ROWS} limit. A parent with that many levels is "
                f"continuous, not tabular, so the table would be a nearest-neighbour memoriser of "
                f"the {len(child)} training rows rather than a conditional distribution. Fit this "
                f"node with a continuous family instead: fit_scm(..., families={{...: ANMFit()}})."
            )

        rows = (
            np.zeros(len(child), dtype=int)
            if not parent_names
            else self._config_index(parents, parent_names, levels, strides)
        )
        counts = np.full((size, len(values)), self.alpha, dtype=float)
        col_of = {v: j for j, v in enumerate(values)}
        for row, value in zip(rows, child, strict=True):
            counts[row, col_of[value]] += 1.0
        table = counts / counts.sum(axis=1, keepdims=True)

        # Mean conditional log-likelihood of the training child values under the fitted table.
        columns: list[int] = [col_of[v] for v in child]
        score = float(np.log(table[rows, columns]).mean())

        cum = torch.tensor(np.cumsum(table, axis=1), dtype=torch.float32)  # type: ignore[reportPrivateImportUsage]
        value_tensor = torch.tensor(values, dtype=torch.float32)  # type: ignore[reportPrivateImportUsage]
        table_tensor = torch.tensor(table, dtype=torch.float32)  # type: ignore[reportPrivateImportUsage]
        level_tensors = {
            name: torch.tensor(levels[name], dtype=torch.float32)  # type: ignore[reportPrivateImportUsage]
            for name in parent_names
        }

        def row_index(parent_values: dict[str, Tensor], n: int) -> Tensor:
            row = torch.zeros(n, dtype=torch.long)  # type: ignore[reportPrivateImportUsage]
            for name, stride in zip(parent_names, strides, strict=True):
                column = parent_values[name].reshape(-1).float()
                # Nearest level, so an unseen/off-grid parent value maps to its closest bucket.
                distance = (column.unsqueeze(1) - level_tensors[name].unsqueeze(0)).abs()
                row = row + distance.argmin(dim=1) * stride
            return row

        def mechanism(parent_values: dict[str, Tensor], noise: Tensor) -> Tensor:
            n = noise.reshape(-1).shape[0]
            row = row_index(parent_values, n)
            picked = (noise.reshape(-1).unsqueeze(1) > cum[row]).sum(dim=1)
            return value_tensor[picked.clamp(max=len(values) - 1)]

        def log_prob(parent_values: dict[str, Tensor], value: Tensor) -> Tensor:
            """Per-sample log P(value | parents) under the fitted table -- ``evaluate_holdout``'s
            score for this non-invertible family, since there is no residual to exploit here."""
            flat = value.reshape(-1).float()
            row = row_index(parent_values, flat.shape[0])
            # Nearest fitted value, so an unseen/off-grid child value scores against its closest
            # bucket instead of a lookup error -- degrades gracefully, matching how mechanism()
            # already handles an off-grid parent value.
            distance = (flat.unsqueeze(1) - value_tensor.unsqueeze(0)).abs()
            col = distance.argmin(dim=1)
            return table_tensor[row, col].log()

        fitted_mechanism = FunctionalMechanism(parent_names, mechanism)
        fitted_mechanism.log_prob = log_prob  # type: ignore[attr-defined]
        return FittedMechanism(
            mechanism=fitted_mechanism,
            noise=Uniform(0.0, 1.0),
            invertible=False,
            score=score,
        )

    @staticmethod
    def _config_index(
        parents: dict[str, np.ndarray],
        parent_names: list[str],
        levels: dict[str, np.ndarray],
        strides: list[int],
    ) -> np.ndarray:
        rows = np.zeros(len(next(iter(parents.values()))), dtype=int)
        for name, stride in zip(parent_names, strides, strict=True):
            rows += np.searchsorted(levels[name], parents[name]) * stride
        return rows


def _poisson_irls(design: np.ndarray, y: np.ndarray, max_iter: int, tol: float) -> np.ndarray:
    """Fit ``log E[y | design] = design @ beta`` by IRLS/Fisher scoring, the standard fit for a
    Poisson GLM under the canonical (log) link (McCullagh & Nelder, *Generalized Linear Models*,
    2nd ed., §2.5).

    ``design``'s first column is the intercept (see :func:`design_matrix`), so a zero-parent fit is
    just a one-column design going through this exact same loop, not a special case.
    """
    n_features = design.shape[1]
    beta = np.zeros(n_features)
    ridge = 1e-8 * np.eye(n_features)
    for _ in range(max_iter):
        eta = np.clip(design @ beta, -30.0, 30.0)
        mu = np.exp(eta)
        working_response = eta + (y - mu) / mu
        lhs = design.T @ (design * mu[:, None]) + ridge
        rhs = design.T @ (mu * working_response)
        beta_next = np.linalg.solve(lhs, rhs)
        step = np.max(np.abs(beta_next - beta))
        beta = beta_next
        if step < tol:
            break
    return beta


class PoissonGLMFit:
    """Count node: a Poisson GLM with a log link, fitted by IRLS.

    ``log E[V | parents] = intercept + w · parents``. Linear in the parents where a conditional
    probability table is exponential in them, which is what makes lag-unrolled count data (6-12
    lagged parents) tractable at all — and it keeps the point-process structure a table discards.

    The mechanism is ``V = F⁻¹(U | parents)`` with ``U ~ Uniform(0, 1)``, the same canonical
    construction :class:`TabularCPT` uses. A Poisson draw is not recoverable from
    ``(parents, count)``, so ``invertible=False``: counterfactuals at this node are genuinely
    unidentified and the L3 guard correctly refuses them. ``log_prob`` is attached so
    :func:`evaluate_holdout` scores this family by mean held-out log-likelihood rather than R².

    Implements the standard IRLS/Fisher-scoring fit for a Poisson GLM (McCullagh & Nelder,
    *Generalized Linear Models*, 2nd ed., §2.5); no external code is ported.
    """

    def __init__(self, max_iter: int = 50, tol: float = 1e-8) -> None:
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, parents: dict[str, np.ndarray], child: np.ndarray) -> FittedMechanism:
        y = np.asarray(child, dtype=float)
        names = sorted(parents)
        design = design_matrix(parents, names, len(y))
        beta = _poisson_irls(design, y, self.max_iter, self.tol)
        intercept = float(beta[0])
        weights = {name: float(beta[i + 1]) for i, name in enumerate(names)}
        coefficients = {"intercept": intercept, **weights}

        def rate(parent_values: dict[str, Tensor], n: int) -> Tensor:
            eta = torch.full((n,), intercept, dtype=torch.float32)  # type: ignore[reportPrivateImportUsage]
            for name in names:
                eta = eta + weights[name] * parent_values[name].reshape(-1).float()
            return eta.clamp(-30.0, 30.0).exp()

        def mechanism(parent_values: dict[str, Tensor], noise: Tensor) -> Tensor:
            flat_noise = noise.reshape(-1).float()
            n = flat_noise.shape[0]
            if n == 0:
                return torch.zeros(0)  # type: ignore[reportPrivateImportUsage]
            lam = rate(parent_values, n)
            # Cap the support so the vectorised CDF is a finite (n, cap+1) table. A draw landing
            # at the cap is astronomically unlikely at these rates (the Poisson tail decays
            # super-exponentially), so clamping to it below is silently correct, not an
            # approximation worth raising over.
            lam_max = float(lam.max())
            cap = max(20, int(np.ceil(lam_max + 10.0 * np.sqrt(lam_max))))
            cells = n * (cap + 1)
            if cells > _MAX_POISSON_CELLS:
                raise ValueError(
                    f"PoissonGLMFit's sampler would need a support table of {cells} cells "
                    f"(n={n} rows x {cap + 1} columns, lambda up to {lam_max:.3g} in this batch) "
                    f"-- above _MAX_POISSON_CELLS={_MAX_POISSON_CELLS}. This table is rebuilt on "
                    f"every mechanism() call and its cost is the PRODUCT of the batch size and the "
                    f"per-row support width, so either factor alone -- a large batch or a large "
                    f"lambda -- can trip it; the numbers above show which one did here. The cap is "
                    f"a fixed module constant with no parameter to raise it, so the fix is on the "
                    f"calling side: a lambda this large usually means an unstable upstream "
                    f"mechanism (e.g. a lag chain whose coefficients amplify rather than decay) "
                    f"rather than real point-process data, so check the fitted coefficients "
                    f"feeding this node; if lambda is ordinary, ask for fewer rows per call."
                )
            counts = torch.arange(cap + 1, dtype=torch.float32)  # type: ignore[reportPrivateImportUsage]
            log_pmf = (
                counts.unsqueeze(0) * lam.log().unsqueeze(1)
                - lam.unsqueeze(1)
                - (counts + 1.0).lgamma().unsqueeze(0)
            )
            cum = log_pmf.exp().cumsum(dim=1)
            picked = (flat_noise.unsqueeze(1) > cum).sum(dim=1)
            return picked.clamp(max=cap).float()

        def log_prob(parent_values: dict[str, Tensor], value: Tensor) -> Tensor:
            """Per-sample log P(value | parents) under the fitted Poisson rate -- what
            evaluate_holdout uses to score this non-invertible family, and what mechanism()'s
            inverse-CDF table is itself built from (one Poisson log-pmf, not two)."""
            flat_value = value.reshape(-1).float()
            lam = rate(parent_values, flat_value.shape[0])
            return flat_value * lam.log() - lam - (flat_value + 1.0).lgamma()

        fitted_mechanism = FunctionalMechanism(names, mechanism)
        fitted_mechanism.coefficients = coefficients  # type: ignore[attr-defined]
        fitted_mechanism.log_prob = log_prob  # type: ignore[attr-defined]

        # In-sample mean log-likelihood of the training child values under the fitted rate --
        # same convention as TabularCPT.score, and routed through the same log_prob used for
        # holdout scoring rather than a second formula.
        child_tensor = torch.tensor(y, dtype=torch.float32)  # type: ignore[reportPrivateImportUsage]
        with torch.no_grad():
            score = float(log_prob(to_parent_tensors(parents, names), child_tensor).mean())

        return FittedMechanism(
            mechanism=fitted_mechanism,
            noise=Uniform(0.0, 1.0),
            invertible=False,
            score=score,
        )

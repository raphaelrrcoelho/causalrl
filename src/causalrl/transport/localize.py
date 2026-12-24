"""Find WHICH mechanisms differ between regimes, instead of being told.

The library carries the whole vocabulary for "these two domains differ in these mechanisms" --
:class:`~causalrl.Regime`, selection diagrams, :func:`~causalrl.identify_transport`,
:func:`~causalrl.transported_effect` -- and every one of them takes the selection set as an
*input*. You have to already know which mechanisms shifted. That is the one end of the transport
loop that was open: nothing here helped you find it, even though the data usually can.

The test is a conditional independence, and it is exact rather than a heuristic. Write ``R`` for
the regime label. The mechanism at node ``V`` is invariant across regimes precisely when

    P(V | Pa(V)) is the same in every regime,  i.e.  V independent of R given Pa(V).

So localising a shift is running the library's own CI test with the regime indicator as one
argument, once per node. Nodes that reject are exactly the ones a selection diagram should mark,
and :attr:`ShiftReport.selection` is in the form :func:`~causalrl.identify_transport` consumes --
which is what closes the loop.

Two tests, by the kind of column:

* ``method="discrete"`` counts cells: any change in ``P(V | Pa(V))`` is in reach, and the columns
  must be integer-coded.
* ``method="regression"`` is for continuous columns. It asks whether the regression of ``V`` on its
  parents, or the spread of its residual, differs by regime. That covers a shifted mean, slope,
  curvature (to second order) or noise level; a shift that leaves the conditional mean and variance
  alone -- a change of noise *shape* -- is invisible to it.

The scope this honestly has: it finds shifts in ``P(V | Pa(V))`` for the graph you supply. It does
not discover the graph, and it inherits that graph's correctness -- a missing edge can show up here
as a "shift" at a node whose parent set is simply wrong. It also tests each node separately, so
with many nodes the usual multiple-comparison caution applies; :func:`localize_mechanism_shift`
reports every node's p-value rather than only the rejections, so a caller can apply their own
correction.

Related to Invariant Causal Prediction (Peters, Buhlmann & Meinshausen, JRSS-B 2016), which runs
the same invariance test across candidate *parent sets* to discover causal structure. Here the
graph is given and the question is inverted: which mechanisms moved. No code is ported.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from causalrl._codes import integer_codes
from causalrl._stats import chi2_sf
from causalrl._typing import FloatArray, IntArray
from causalrl.certify.certificate import (
    Assumption,
    Certificate,
    EstimandSpec,
    Kind,
    Provenance,
    Witness,
)
from causalrl.discovery import conditional_mutual_information
from causalrl.discovery.ci_continuous import (
    SERIAL_ALPHA,
    NoiseModel,
    dependent_wald,
    held_out_residuals,
    long_run_covariance,
    partial_f_tests,
    serial_correlation_test,
)
from causalrl.graphs.causal_graph import CausalGraph

__all__ = ["MechanismShift", "ShiftReport", "localize_mechanism_shift"]

_REGIME_COLUMN = "__regime__"


@dataclass(frozen=True)
class MechanismShift:
    """The invariance verdict at one node.

    ``statistic`` is the G-test statistic ``2 n I(V; R | Pa(V))`` in nats-times-samples, which is
    asymptotically chi-squared under invariance; ``p_value`` is its upper tail. ``shifted`` is the
    verdict at the caller's ``alpha``, and is what puts the node in the selection set.

    From the regression method, ``statistic`` belongs to whichever of the mean and spread tests is
    the more significant, ``p_value`` is already doubled for having looked at both, ``cmi`` is
    ``statistic / 2n`` (exact for independent Gaussian noise), and ``mean_p_value`` /
    ``spread_p_value`` keep the two apart -- only a shifted *mean* changes what a policy should
    expect next. Both are ``None`` from the discrete method.

    ``dependent_noise`` marks a node whose residuals were serially correlated: something slow is
    missing from its parents, or the regression is too rigid for it. ``statistic`` is then an ``F``,
    and a shift found there has a second explanation -- what is missing relates to the parents
    differently in the two logs, as it will when the policies differ, with the mechanism itself
    unchanged.
    """

    node: str
    parents: tuple[str, ...]
    cmi: float
    statistic: float
    df: int
    p_value: float
    shifted: bool
    mean_p_value: float | None = None
    spread_p_value: float | None = None
    dependent_noise: bool = False


class ShiftReport:
    """Which mechanisms moved between regimes, and the selection set that follows."""

    def __init__(
        self,
        shifts: Sequence[MechanismShift],
        *,
        regimes: Sequence[str],
        alpha: float,
        method: str = "conditional-invariance-test",
        correction: str = "none",
    ):
        self._shifts = tuple(shifts)
        self.regimes = tuple(regimes)
        self.alpha = float(alpha)
        self.method = method
        self.correction = correction

    @property
    def shifts(self) -> tuple[MechanismShift, ...]:
        """Every node's verdict, in the graph's topological order -- not only the rejections."""
        return self._shifts

    @property
    def selection(self) -> frozenset[str]:
        """The shifted nodes, ready to hand to :func:`~causalrl.identify_transport`."""
        return frozenset(s.node for s in self._shifts if s.shifted)

    @property
    def invariant(self) -> frozenset[str]:
        """Nodes whose mechanism the data give no reason to think moved."""
        return frozenset(s.node for s in self._shifts if not s.shifted)

    def to_certificate(self) -> Certificate:
        """Same as :meth:`certificate`; the :class:`~causalrl.certify.SupportsCertificate` hook."""
        return self.certificate()

    def certificate(self) -> Certificate:
        """An ``EMPIRICAL`` certificate: this is a hypothesis test, not an identification result.

        Failing to reject invariance is not proof of it, and the certificate says so rather than
        reporting the invariant set as established. Anything built on top -- a transport formula
        keyed on :attr:`selection` -- inherits that.
        """
        shifted = sorted(self.selection)
        return Certificate(
            claim=(
                f"{len(shifted)} of {len(self._shifts)} mechanisms differ across regimes "
                f"{list(self.regimes)} at alpha={self.alpha:g}"
                + (f": {', '.join(shifted)}" if shifted else "")
            ),
            estimand=EstimandSpec(query="see", target="mean"),
            kind=Kind.EMPIRICAL,
            value=None,
            alpha=self.alpha,
            assumptions=(
                Assumption(
                    name="supplied-graph-is-correct",
                    params={"n_nodes": len(self._shifts)},
                    checkable=False,
                ),
                Assumption(
                    name=(
                        "no-multiplicity-correction"
                        if self.correction == "none"
                        else f"{self.correction}-correction"
                    ),
                    params={"n_tests": len(self._shifts)},
                    checkable=True,
                    diagnostic={s.node: s.p_value for s in self._shifts},
                ),
            ),
            method=self.method,
            witness=Witness("selection-set", {"selection": shifted}),
            hedge=None,
            provenance=Provenance.create(),
        )

    def summary(self) -> str:
        lines = [f"ShiftReport(regimes={list(self.regimes)}, alpha={self.alpha:g})"]
        for s in self._shifts:
            verdict = "SHIFTED " if s.shifted else "invariant"
            detail = f"G={s.statistic:.2f}, df={s.df}"
            if s.mean_p_value is not None and s.spread_p_value is not None:
                detail = f"mean p={s.mean_p_value:.4f}, spread p={s.spread_p_value:.4f}"
                if s.dependent_noise:
                    detail += "; serially correlated noise, so possibly a hidden influence instead"
            lines.append(f"  {verdict} {s.node}: p={s.p_value:.4f} ({detail})")
        return "\n".join(lines)


_HINT = 'For continuous columns pass method="regression".'

_MIN_SPREAD_DOF = 10
"""Residual degrees of freedom a regime needs before its noise level is worth comparing."""

_MIN_SPREAD_ROWS_DEPENDENT = 200
"""Rows a regime needs for the same when its noise is serially correlated. A regression absorbs slow
noise well beyond its degrees of freedom, so a short log always looks quieter than a long one."""


def _design(parents: Sequence[FloatArray], n: int, degree: int) -> FloatArray:
    """Intercept plus the standardised parents, with squares and products for ``degree=2``."""
    raw = np.column_stack(parents) if parents else np.zeros((n, 0))
    sd = raw.std(axis=0)
    sd[sd < 1e-12] = 1.0
    z = (raw - raw.mean(axis=0)) / sd
    terms = [np.ones((n, 1)), z]
    if degree == 2:
        terms.append(z**2)
        terms.extend(z[:, i : i + 1] * z[:, i + 1 :] for i in range(z.shape[1] - 1))
    return np.column_stack(terms)


def _orthonormal(design: FloatArray) -> tuple[FloatArray, FloatArray]:
    """``(q, to_coef)``: a basis of the design's span, and the map from it to coefficients."""
    u, s, vt = np.linalg.svd(design, full_matrices=False)
    keep = s > 1e-10 * float(s[0])
    return u[:, keep], vt[keep].T / s[keep]


def _prediction_shift(
    design: FloatArray, y: FloatArray, regime: IntArray, codes: IntArray
) -> tuple[float, float, int]:
    """Mean-shift test under serially dependent noise: ``(statistic, p_value, df)``.

    Fit the mechanism on the first regime, predict each other one, and ask whether the errors made
    there line up with anything the mechanism reads. Two sources of error are allowed for: the noise
    of the new log, whose long-run variance is estimated *from that log* -- however short -- and the
    first regime's own estimation error. A variance pooled over both logs would describe the longer
    one and see a short log's few slow swings as a certain shift.

    Several regimes are each compared with the first; the smallest p-value is Bonferroni-corrected.
    """
    first = regime == codes[0]
    q0, to_coef = _orthonormal(design[first])
    coef = to_coef @ (q0.T @ y[first])
    held_out = held_out_residuals(q0, (y[first] - design[first] @ coef)[:, None])
    results: list[tuple[float, float, int]] = []
    for c in codes[1:]:
        rows = regime == c
        q, _ = _orthonormal(design[rows])
        errors = y[rows] - design[rows] @ coef
        m = q.shape[1]
        new_noise, b = long_run_covariance(q * errors[:, None], n_tested=m)
        old_noise, b0 = long_run_covariance(q0 * held_out, n_tested=m)
        carry = q.T @ design[rows] @ to_coef
        cov = new_noise + carry @ old_noise @ carry.T
        statistic, p_value = dependent_wald(q.T @ errors, cov, min(b, b0))
        results.append((statistic, p_value, m))
    statistic, p_value, m = min(results, key=lambda r: r[1])
    return statistic, min(1.0, p_value * len(results)), m


def regression_shift(
    node: str,
    y: FloatArray,
    parents: Mapping[str, FloatArray],
    regime: IntArray,
    *,
    alpha: float,
    degree: int = 2,
    noise: NoiseModel = "auto",
    episodes: IntArray | None = None,
) -> MechanismShift:
    """Test ``y | parents`` for a regime difference in its regression or its residual spread.

    ``parents`` holds one column block per parent (a categorical parent as a dummy block) and
    ``regime`` an integer code per row.

    The **mean** test, for independent noise, is a Chow test: do regime dummies, alone and
    multiplied into the ``degree``-order terms of the parents, add anything to the pooled
    regression? With serially correlated noise it is :func:`_prediction_shift` instead. The
    **spread** test asks whether the *size* of the residual differs, fitted regime by regime so that
    a mean shift cannot pass for a spread shift. When a regime has too few rows to show its own
    noise level the spread test is skipped (``spread_p_value`` is ``1``); the mean test still runs.
    """
    if noise not in ("auto", "independent", "dependent"):
        raise ValueError(f"unknown noise {noise!r}; use 'auto', 'independent' or 'dependent'")
    n = y.shape[0]
    codes = np.unique(regime)
    names = sorted(parents)
    design = _design([parents[p] for p in names], n, degree)
    basis = design[:, 1:]
    dummies = np.column_stack([(regime == c).astype(np.float64) for c in codes[1:]])

    # Fit each regime alone: its residuals carry its noise with any mean shift already taken out.
    resid = np.zeros_like(y)
    size = np.ones(n, dtype=np.float64)
    enough = True
    serial_p = 1.0
    shortest = n
    tiny = 1e-9 * float(np.std(y))  # below this a residual is rounding error, not noise
    for c in codes:
        rows = regime == c
        q, _ = _orthonormal(design[rows])
        r = y[rows] - q @ (q.T @ y[rows])
        r[np.abs(r) <= tiny] = 0.0
        shortest = min(shortest, int(rows.sum()))
        dof = int(rows.sum()) - q.shape[1]
        if dof < _MIN_SPREAD_DOF:  # (nearly) interpolated: its residuals say nothing about noise
            enough = False
            continue
        # Each regime loses its own degrees of freedom. Uncorrected, the smaller sample, overfitted
        # more, would show the smaller residuals and read as a quieter mechanism.
        resid[rows] = r * np.sqrt(rows.sum() / dof)
        size[rows] = np.sqrt(float(r @ r) / dof)
        within = None if episodes is None else episodes[rows]
        serial = serial_correlation_test(r[:, None], q, episodes=within)
        serial_p = min(serial_p, float(serial[0]) * len(codes))
    dependent = noise == "dependent" or (noise == "auto" and serial_p < SERIAL_ALPHA)
    model: NoiseModel = "dependent" if dependent else "independent"
    spread_p, spread_stat, spread_df = 1.0, 0.0, dummies.shape[1]
    if enough and not (dependent and shortest < _MIN_SPREAD_ROWS_DEPENDENT):
        if dependent:
            one = np.ones((n, 1))
            spread_stat, spread_p, spread_df = _prediction_shift(one, np.abs(resid), regime, codes)
        else:
            spread = partial_f_tests(
                [dummies], np.abs(resid), given=basis, noise=model, episodes=episodes
            )
            spread_stat, spread_p = float(spread.statistic[0, 0]), float(spread.p_value[0, 0])

    if dependent:
        mean_stat, mean_p, mean_df = _prediction_shift(design, y, regime, codes)
    else:
        products = [basis * dummies[:, j : j + 1] for j in range(dummies.shape[1])]
        # The pooled fit assumes one noise level and would blame the mean for the noisier regime's
        # scatter, so when the levels differ, weight by them. Only then: weights estimated from a
        # short log are themselves noisy, and cost the test its level for nothing.
        weigh = enough and spread_p < SERIAL_ALPHA and float(size.max()) > tiny
        mean = partial_f_tests(
            [np.column_stack([dummies, *products])],
            y,
            given=basis,
            noise=model,
            episodes=episodes,
            row_scale=np.maximum(size, 1e-6 * size.max()) if weigh else None,
        )
        mean_stat, mean_p = float(mean.statistic[0, 0]), float(mean.p_value[0, 0])
        mean_df = int(mean.df[0])

    p_value = min(1.0, 2.0 * min(mean_p, spread_p))
    by_mean = mean_p <= spread_p
    statistic = mean_stat if by_mean else spread_stat
    return MechanismShift(
        node=node,
        parents=tuple(names),
        cmi=statistic / (2.0 * n),
        statistic=statistic,
        df=mean_df if by_mean else spread_df,
        p_value=p_value,
        shifted=p_value < alpha,
        mean_p_value=mean_p,
        spread_p_value=spread_p,
        dependent_noise=dependent,
    )


def localize_mechanism_shift(
    data_by_regime: Mapping[str, Mapping[str, np.ndarray]],
    *,
    graph: CausalGraph,
    alpha: float = 0.05,
    method: Literal["discrete", "regression"] = "discrete",
) -> ShiftReport:
    """Test each node's mechanism for invariance across regimes; emit the selection set.

    ``data_by_regime`` maps a regime name to its columns -- at least two regimes, each carrying
    every node of ``graph``.

    ``method="discrete"`` needs integer-coded columns and raises ``ValueError`` on any other.
    Binning a continuous variable makes it run, and makes it ask about the binned mechanism.
    ``method="regression"`` takes continuous (or 0/1) columns as they are and tests the conditional
    mean, to second order in the parents, and the residual spread. It reads the row order: rows
    logged over time must be in time order for its false-positive rate to hold. For logged
    transitions of an MDP use :func:`causalrl.localize_dynamics_shift`, which also knows about
    episodes and categorical actions.

    Returns a :class:`ShiftReport` whose :attr:`~ShiftReport.selection` plugs straight into
    :func:`~causalrl.identify_transport`.
    """
    if len(data_by_regime) < 2:
        raise ValueError(
            f"localize_mechanism_shift needs at least 2 regimes, got {len(data_by_regime)}: "
            "invariance is a statement about a comparison, and there is nothing to compare a "
            "single regime with."
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha={alpha} must lie in (0, 1)")
    if method not in ("discrete", "regression"):
        raise ValueError(f"unknown method {method!r}; use 'discrete' or 'regression'")

    regimes = list(data_by_regime)
    nodes = graph.topological_order()
    for name, columns in data_by_regime.items():
        missing = [node for node in nodes if node not in columns]
        if missing:
            raise KeyError(f"regime {name!r} is missing column(s) for graph node(s): {missing}")

    regime = np.concatenate(
        [
            np.full(len(np.asarray(data_by_regime[r][nodes[0]]).ravel()), i, dtype=np.int64)
            for i, r in enumerate(regimes)
        ]
    )
    n = len(regime)
    if method == "regression":
        columns = {
            node: np.concatenate(
                [np.asarray(data_by_regime[r][node], dtype=np.float64).ravel() for r in regimes]
            )
            for node in nodes
        }
        return ShiftReport(
            [
                regression_shift(
                    node,
                    columns[node],
                    {p: columns[p][:, None] for p in graph.parents(node)},
                    regime,
                    alpha=alpha,
                    episodes=regime,
                )
                for node in nodes
            ],
            regimes=regimes,
            alpha=alpha,
            method="regression-invariance-test",
        )

    pooled: dict[str, np.ndarray] = {
        node: np.concatenate(
            [integer_codes(data_by_regime[r][node], node, hint=_HINT) for r in regimes]
        )
        for node in nodes
    }
    pooled[_REGIME_COLUMN] = regime

    shifts: list[MechanismShift] = []
    for node in nodes:
        parents = tuple(sorted(graph.parents(node)))
        cmi = conditional_mutual_information(pooled, node, _REGIME_COLUMN, list(parents))
        statistic = 2.0 * n * cmi
        # Degrees of freedom for the conditional G-test: (levels-1)(regimes-1) per observed
        # parent configuration. Counting only OBSERVED configurations matters -- an unobserved
        # cell contributes nothing to the statistic, so charging df for it would only make the
        # test conservative in proportion to how sparse the parent space is.
        if parents:
            observed_configs = len({tuple(int(pooled[p][i]) for p in parents) for i in range(n)})
        else:
            observed_configs = 1
        df = max(1, (len(np.unique(pooled[node])) - 1) * (len(regimes) - 1) * observed_configs)
        p_value = chi2_sf(statistic, df)
        shifts.append(
            MechanismShift(
                node=node,
                parents=parents,
                cmi=cmi,
                statistic=statistic,
                df=df,
                p_value=p_value,
                shifted=p_value < alpha,
            )
        )
    return ShiftReport(shifts, regimes=regimes, alpha=alpha)

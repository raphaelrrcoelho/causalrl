"""Which of an environment's mechanisms changed between two logs.

A policy trained in one environment and deployed in another usually meets a world where *most*
mechanisms are the ones it was trained on. :func:`localize_dynamics_shift` says which are not: for
each output of a :class:`~causalrl.dynamics.graph.DynamicsGraph` -- every next-state coordinate and
the reward -- it tests whether the output's regression on its graph parents, or the spread around
it, differs between the logs.

This is :func:`causalrl.localize_mechanism_shift` (the invariance test behind transport) for
transitions instead of columns. Only the outputs are tested. The inputs ``s_t`` and ``a_t`` are not
mechanisms of the environment: their distribution moves whenever the logging policy does, and since
every test conditions on the parents, two policies in the *same* environment report no shift.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np

from causalrl._basis import one_hot
from causalrl._typing import FloatArray
from causalrl.data.transitions import FactoredTransitions
from causalrl.discovery.ci_continuous import NoiseModel
from causalrl.dynamics.graph import DynamicsGraph
from causalrl.transport.localize import ShiftReport, regression_shift

__all__ = ["localize_dynamics_shift"]


def localize_dynamics_shift(
    data_by_regime: Mapping[str, FactoredTransitions],
    graph: DynamicsGraph,
    *,
    alpha: float = 0.05,
    correction: Literal["none", "bonferroni"] = "bonferroni",
    test: Literal["linear", "quadratic"] = "quadratic",
    noise: NoiseModel = "auto",
) -> ShiftReport:
    """Test every mechanism of ``graph`` for a difference between the logs.

    Returns a :class:`~causalrl.ShiftReport` over the graph's output names (``"x'"``, ``"reward"``):
    ``selection`` holds the ones that moved, and each entry of ``shifts`` separates a shifted mean
    from a shifted noise level. ``correction="bonferroni"`` divides ``alpha`` by the number of
    outputs, so ``alpha`` bounds the chance of *any* false shift.

    What it relies on: the graph is right for every log (a parent missing from the graph can surface
    here as a shift, when only that parent's distribution moved); ``test`` is flexible enough for
    the mechanisms (a curve fitted by a line has a different best line wherever the policy goes,
    which reads as a shift -- hence ``"quadratic"`` by default); and rows of an episode are in time
    order.
    """
    if len(data_by_regime) < 2:
        raise ValueError(
            f"localize_dynamics_shift needs at least 2 regimes, got {len(data_by_regime)}"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha={alpha} must lie in (0, 1)")
    if test not in ("linear", "quadratic"):
        raise ValueError(f"unknown test {test!r}; use 'linear' or 'quadratic'")
    regimes = list(data_by_regime)
    logs = [data_by_regime[r] for r in regimes]
    for name, log in data_by_regime.items():
        if log.state_names != graph.state_names or log.action_names != graph.action_names:
            raise ValueError(f"regime {name!r} and the graph name different coordinates")
    # concat refuses mixed action types and numbers episodes so that none spans two logs.
    pooled = logs[0]
    for log in logs[1:]:
        pooled = pooled.concat(log)
    regime = np.repeat(np.arange(len(logs)), [len(log) for log in logs])

    columns: dict[str, FloatArray] = {
        s: pooled.states[:, i : i + 1] for i, s in enumerate(pooled.state_names)
    }
    if pooled.discrete:
        assert pooled.n_actions is not None
        columns[pooled.action_names[0]] = one_hot(pooled.action_codes, pooled.n_actions)[:, 1:]
    else:
        for j, a in enumerate(pooled.action_names):
            columns[a] = pooled.action_design()[:, j : j + 1]
    targets = [*(pooled.next_states[:, i] for i in range(pooled.state_dim)), pooled.rewards]

    threshold = alpha / len(graph.outputs) if correction == "bonferroni" else alpha
    shifts = [
        regression_shift(
            out,
            y,
            {p: columns[p] for p in graph.parents[out]},
            regime,
            alpha=threshold,
            degree=1 if test == "linear" else 2,
            noise=noise,
            episodes=pooled.episode_ids,
        )
        for out, y in zip(graph.outputs, targets, strict=True)
    ]
    return ShiftReport(
        shifts,
        regimes=regimes,
        alpha=threshold,
        method="regression-invariance-test",
        correction=correction,
    )

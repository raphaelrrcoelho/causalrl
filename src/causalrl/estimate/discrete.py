"""Evaluate an identified estimand on discrete data: the plug-in estimators of the ID family.

:func:`estimate_effect` runs the ID algorithm and evaluates the resulting estimand on the empirical
joint of the data; :func:`estimate_effect_with_experiments` does the same for gID, drawing each
experimental c-factor from the matching experiment's data. Both are exact plug-in evaluations, with
no smoothing: a configuration absent from the data contributes nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from causalrl.graphs.causal_graph import CausalGraph
from causalrl.identification.estimand import (
    EvalContext,
    empirical_joint,
    eval_observational,
    evaluate,
)
from causalrl.identification.id_algorithm import identify_effect, identify_effect_with_experiments

__all__ = ["estimate_effect", "estimate_effect_with_experiments"]


def estimate_effect(
    graph: CausalGraph,
    treatment: Iterable[str],
    outcome: Iterable[str],
    data: Mapping[str, np.ndarray],
    *,
    do: Mapping[str, int],
) -> dict[tuple[int, ...], float]:
    """Estimate ``P(outcome | do(treatment = do))`` from observational ``data`` via the ID estimand.

    Identifies the effect (raising if it cannot), then evaluates the resulting estimand on the
    empirical joint of ``data`` (discrete integer columns over ``graph.nodes``) at the intervention
    ``do``. Returns the outcome distribution as ``{assignment: probability}`` with assignments keyed
    in ``sorted(outcome)`` order.
    """
    estimand = identify_effect(graph, treatment, outcome, return_certificate=False)
    factor = eval_observational(estimand, empirical_joint(data, graph.nodes))
    factor = factor.condition(do)
    targets = sorted(outcome)
    factor = factor.marginalize(set(factor.variables) - set(targets)).reorder(targets)
    return dict(factor.table)


def estimate_effect_with_experiments(
    graph: CausalGraph,
    treatment: Iterable[str],
    outcome: Iterable[str],
    data: Mapping[str, np.ndarray],
    experiments_data: Mapping[frozenset[str], Mapping[str, np.ndarray]],
    *,
    do: Mapping[str, int],
) -> dict[tuple[int, ...], float]:
    """Estimate ``P(outcome | do(treatment = do))`` from observational ``data`` plus experiments.

    ``experiments_data`` maps each available intervention target (a ``frozenset`` of variables) to a
    dataset drawn from ``do(target)`` over ``graph.nodes``. Identifies the effect via gID
    (:func:`identify_effect_with_experiments`), then evaluates the estimand against the empirical
    observational joint and each experiment's empirical c-factor. Returns the outcome distribution
    keyed in ``sorted(outcome)`` order.
    """
    estimand = identify_effect_with_experiments(graph, treatment, outcome, experiments_data.keys())
    obs = empirical_joint(data, graph.nodes)
    experiments = {
        target: empirical_joint(rows, graph.nodes) for target, rows in experiments_data.items()
    }
    factor = evaluate(estimand, EvalContext(obs, experiments, {}, {})).condition(do)
    targets = sorted(outcome)
    factor = factor.marginalize(set(factor.variables) - set(targets)).reorder(targets)
    return dict(factor.table)


# --------------------------------------------------------------------------------------------------
# Transportability (sID / mz / meta): identify a target effect P*(y | do(x)) across one or more
# source domains, each a selection diagram optionally carrying surrogate experiments. Each target
# c-factor is resolved by searching the domains that can supply it; if none can, the c-factor forms
# a transport-hedge and the effect is not transportable.
# --------------------------------------------------------------------------------------------------

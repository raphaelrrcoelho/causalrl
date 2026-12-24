"""Estimation layer for transportability.

The shipped :func:`~causalrl.transport.formula.transport_formula` decides *whether* an effect
``P*(outcome | do(treatment))`` transports across a selection diagram (source vs target mechanisms)
and returns the closed form; :func:`~causalrl.transport.formula.transported_effect` estimates
it from two :class:`StructuralCausalModel` objects. This module adds the **data-plane** estimator:
given source and target *observational data* (numpy, discrete adjustment covariates), it estimates
the transported mean and returns a unified :class:`Certificate`:

* transportable ``direct`` -> the source interventional mean (back-door g-computation) transfers.
* transportable ``adjustment`` -> source conditionals reweighted by the target covariate marginal.
* not transportable -> a hedge; ``transport_regret_certificate`` is the shipped floor.

Discrete adjustment covariates are assumed (as in the shipped ``transported_effect``); the estimate
is g-computation over their strata, renormalised over strata present in both samples.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from causalrl._codes import integer_codes
from causalrl._typing import FloatArray
from causalrl.certify.certificate import (
    Assumption,
    Certificate,
    EstimandSpec,
    Hedge,
    Kind,
    Provenance,
    Witness,
)
from causalrl.exceptions import CausalGraphError, NotIdentifiableError
from causalrl.graphs import graph_hash
from causalrl.graphs.causal_graph import CausalGraph
from causalrl.identification.criteria import backdoor_adjustment_set
from causalrl.identification.estimand import (
    EvalContext,
    empirical_joint,
    evaluate,
)
from causalrl.ope.longitudinal import OutcomeFactory, sequential_ice_values
from causalrl.transport.diagram import SelectionDiagram
from causalrl.transport.formula import transport_formula
from causalrl.transport.identify import (
    Domain,
    identify_transport,
    identify_transport_general,
)

__all__ = [
    "certify_transported_effect",
    "certify_transported_policy_value",
    "estimate_transport_general",
    "estimate_transported_effect",
    "transport_gcomp",
    "transport_sequential_gcomp",
]


def _strata_keys(data: Mapping[str, Any], z_vars: list[str]) -> list[tuple[int, ...]]:
    cols = [integer_codes(data[z], z).tolist() for z in z_vars]
    return [tuple(k) for k in zip(*cols, strict=True)]


def transport_gcomp(
    conditional: Mapping[str, Any],
    marginal: Mapping[str, Any],
    *,
    treatment: str,
    outcome: str,
    adjustment: list[str],
    treated_value: float = 1.0,
) -> float:
    """g-computation ``sum_z E_conditional[outcome | treatment=treated_value, z] P_marginal(z)``.

    ``conditional`` supplies the outcome conditionals (the source); ``marginal`` supplies ``P(z)``
    (the source itself for ``direct`` transport, the target for ``adjustment``). Renormalises over
    strata present in both. Raises ``ValueError`` if the treated arm or the overlap is empty, or if
    an adjustment column is not integer-coded (a continuous one has no strata to sum over).
    """
    xc = np.asarray(conditional[treatment], dtype=np.float64)
    yc = np.asarray(conditional[outcome], dtype=np.float64)
    treated = xc == treated_value
    if not bool(treated.any()):
        raise ValueError(f"no source units at {treatment}={treated_value}")
    if not adjustment:
        return float(yc[treated].mean())

    keys_c = _strata_keys(conditional, adjustment)
    keys_m = _strata_keys(marginal, adjustment)
    sums: dict[tuple[int, ...], float] = {}
    counts: dict[tuple[int, ...], int] = {}
    for k, y, t in zip(keys_c, yc.tolist(), treated.tolist(), strict=True):
        if t:
            sums[k] = sums.get(k, 0.0) + y
            counts[k] = counts.get(k, 0) + 1

    marginal_counts = Counter(keys_m)
    n_marginal = len(keys_m)
    total = 0.0
    weight = 0.0
    for k, cnt in marginal_counts.items():
        if k in counts:
            p_z = cnt / n_marginal
            total += (sums[k] / counts[k]) * p_z
            weight += p_z
    if weight == 0.0:
        raise ValueError("no adjustment strata shared between source and marginal samples")
    return total / weight


def _hedged(
    treatment: str, outcome: str, selection: list[str], diagram: SelectionDiagram, reason: str
) -> Certificate:
    return Certificate(
        claim=f"P*({outcome} | do({treatment})) refused: {reason}",
        estimand=EstimandSpec(query="transport", target="mean", domains=("source", "target")),
        kind=Kind.IDENTIFIED,
        value=None,
        alpha=None,
        assumptions=(),
        method="refused",
        witness=None,
        hedge=Hedge(
            reason=reason,
            detail={"selection": selection, "fallback": "transport_regret_certificate"},
        ),
        provenance=Provenance.create(graph_hash=graph_hash(diagram.graph)),
    )


def certify_transported_effect(
    diagram: SelectionDiagram,
    source_data: Mapping[str, Any],
    target_data: Mapping[str, Any],
    *,
    treatment: str,
    outcome: str,
    treated_value: float = 1.0,
    max_adjustment_size: int = 3,
) -> Certificate:
    """Certify the transported mean ``E*[outcome | do(treatment=treated_value)]`` from data.

    Uses the shipped :func:`~causalrl.transport.formula.transport_formula` to decide
    transportability, then estimates the closed form from ``source_data`` / ``target_data`` (numpy,
    discrete adjustment covariates). Returns a ``kind=IDENTIFIED`` certificate with the point value
    and the transport witness, or a hedged certificate when the effect is not transportable.
    """
    formula = transport_formula(
        diagram, treatment=treatment, outcome=outcome, max_adjustment_size=max_adjustment_size
    )
    selection = sorted(diagram.selection_variables)
    if formula is None:
        return _hedged(treatment, outcome, selection, diagram, "non-transportable")

    if formula.kind == "direct":
        try:
            adjustment = sorted(backdoor_adjustment_set(diagram.graph, treatment, outcome))
        except NotIdentifiableError:
            return _hedged(treatment, outcome, selection, diagram, "source-effect-unsupported")
        marginal: Mapping[str, Any] = source_data  # direct: source interventional law transfers
        witness_kind = "direct-transport"
    else:
        adjustment = sorted(formula.adjustment_set)
        marginal = target_data  # adjustment: reweight by the target covariate marginal
        witness_kind = "s-admissible-adjustment"

    value = transport_gcomp(
        source_data,
        marginal,
        treatment=treatment,
        outcome=outcome,
        adjustment=adjustment,
        treated_value=treated_value,
    )
    return Certificate(
        claim=f"E*[{outcome} | do({treatment}={treated_value:g})] = {value:.4g}",
        estimand=EstimandSpec(query="transport", target="mean", domains=("source", "target")),
        kind=Kind.IDENTIFIED,
        value=value,
        alpha=None,
        assumptions=(
            Assumption(name="selection-diagram", params={"selection": selection}, checkable=True),
        ),
        method=f"transport-{formula.kind}",
        witness=Witness(
            kind=witness_kind,
            detail={
                "adjustment_set": adjustment,
                "selection": selection,
                "formula": formula.expression,
            },
        ),
        hedge=None,
        provenance=Provenance.create(graph_hash=graph_hash(diagram.graph)),
    )


def _stack_named(data: Mapping[str, Any], names: list[str]) -> FloatArray:
    return np.column_stack([np.asarray(data[nm], dtype=np.float64) for nm in names])


def transport_sequential_gcomp(
    source_values: Sequence[float],
    baseline_source: list[tuple[int, ...]],
    baseline_target: list[tuple[int, ...]],
) -> float:
    """Reweight per-unit source ICE values to the target baseline marginal over discrete strata.

    ``source_values[i]`` is a source unit's iterated-conditional-expectation policy value given its
    baseline stratum ``baseline_source[i]``; averaging within stratum and reweighting by the target
    stratum marginal transports the sequential policy value to the target baseline distribution.
    Renormalises over shared strata. An empty baseline (no shift) reduces to the source mean.
    """
    sums: dict[tuple[int, ...], float] = {}
    counts: dict[tuple[int, ...], int] = {}
    for k, q in zip(baseline_source, source_values, strict=True):
        sums[k] = sums.get(k, 0.0) + float(q)
        counts[k] = counts.get(k, 0) + 1
    target_counts = Counter(baseline_target)
    n_target = len(baseline_target)
    total = 0.0
    weight = 0.0
    for k, cnt in target_counts.items():
        if k in counts:
            p_z = cnt / n_target
            total += (sums[k] / counts[k]) * p_z
            weight += p_z
    if weight == 0.0:
        raise ValueError("no baseline strata shared between source and target samples")
    return total / weight


def _hedged_sequential(
    diagram: SelectionDiagram, selection: list[str], horizon: int, *, reason: str
) -> Certificate:
    return Certificate(
        claim=f"V*(pi) over horizon {horizon} refused: {reason}",
        estimand=EstimandSpec(query="policy_value", target="mean", domains=("source", "target")),
        kind=Kind.IDENTIFIED,
        value=None,
        alpha=None,
        assumptions=(),
        method="refused",
        witness=None,
        hedge=Hedge(
            reason=reason,
            detail={
                "selection": selection,
                "fallback": "transport_regret_certificate",
                "note": (
                    "sequential/policy-value transport is identified here only when the selection "
                    "difference is confined to the baseline distribution"
                ),
            },
        ),
        provenance=Provenance.create(graph_hash=graph_hash(diagram.graph)),
    )


def certify_transported_policy_value(
    diagram: SelectionDiagram,
    source_data: Mapping[str, Any],
    target_data: Mapping[str, Any],
    *,
    stages: Sequence[Mapping[str, Any]],
    outcome: str,
    target_actions: Sequence[float],
    alpha: float = 0.05,
    outcome_model: OutcomeFactory | None = None,
    policy: str = "pi",
) -> Certificate:
    """Certify a deterministic policy's transported finite-horizon value (hedge-first).

    ``stages[t]`` is ``{"history": (names...), "treatment": name}`` for stage ``t``;
    ``target_actions`` gives a constant target action per stage. Sequential/policy-value transport
    is research-grade, so this is **identified only in one subcase** — when the selection difference
    is confined to the baseline distribution ``H_1`` (a population shift, downstream mechanisms
    shared): the source sequential g-computation is reweighted to the target baseline marginal
    (discrete baseline strata, as in :func:`certify_transported_effect`). Any selection node on a
    time-varying covariate, treatment, or the outcome yields a **hedge**, with
    ``transport_regret_certificate`` the shipped floor. Sequential ignorability is recorded as a
    non-checkable assumption.
    """
    if not stages:
        raise ValueError("need at least one stage")
    if len(target_actions) != len(stages):
        raise ValueError("target_actions must have one action per stage")
    baseline_vars = [str(v) for v in stages[0]["history"]]
    selection = frozenset(diagram.selection_variables)
    horizon = len(stages)

    if not selection <= set(baseline_vars):
        return _hedged_sequential(
            diagram, sorted(selection), horizon, reason="non-transportable-sequential"
        )

    y_src = np.asarray(source_data[outcome], dtype=np.float64)
    n_src = len(y_src)
    histories = [_stack_named(source_data, list(s["history"])) for s in stages]
    treatments = [np.asarray(source_data[s["treatment"]], dtype=np.float64) for s in stages]
    tgt_actions = [np.full(n_src, float(a), dtype=np.float64) for a in target_actions]
    q1 = sequential_ice_values(
        histories, treatments, tgt_actions, y_src, outcome_model=outcome_model
    )

    if baseline_vars:
        baseline_src = _strata_keys(source_data, baseline_vars)
        baseline_tgt = _strata_keys(target_data, baseline_vars)
    else:
        n_tgt = len(np.asarray(target_data[outcome]))
        baseline_src = [() for _ in range(n_src)]
        baseline_tgt = [() for _ in range(n_tgt)]
    value = transport_sequential_gcomp(q1.tolist(), baseline_src, baseline_tgt)

    return Certificate(
        claim=f"V*({policy}) over horizon {horizon} = {value:.4g}",
        estimand=EstimandSpec(
            query="policy_value", target="mean", policy=policy, domains=("source", "target")
        ),
        kind=Kind.IDENTIFIED,
        value=value,
        alpha=alpha,
        assumptions=(
            Assumption("sequential-ignorability", {"horizon": horizon}, checkable=False),
            Assumption(
                "selection-diagram",
                {"selection": sorted(selection), "scope": "baseline-only"},
                checkable=True,
            ),
        ),
        method="sequential-transport-gcomp",
        witness=Witness(
            kind="sequential-baseline-transport",
            detail={"baseline": baseline_vars, "selection": sorted(selection), "horizon": horizon},
        ),
        hedge=None,
        provenance=Provenance.create(graph_hash=graph_hash(diagram.graph)),
    )


def estimate_transport_general(
    target_graph: CausalGraph,
    treatment: Iterable[str],
    outcome: Iterable[str],
    domains: Iterable[Domain],
    *,
    domain_data: Mapping[str, Mapping[str, np.ndarray]],
    experiment_data: Mapping[tuple[str, frozenset[str]], Mapping[str, np.ndarray]] | None = None,
    do: Mapping[str, int],
) -> dict[tuple[int, ...], float]:
    """Estimate the target effect ``P*(outcome | do(treatment = do))`` across ``domains``.

    ``domain_data`` maps each domain name (including ``"target"``) to an observational dataset over
    ``target_graph.nodes``; ``experiment_data`` maps ``(domain, frozenset(target))`` to a randomized
    experimental dataset. Identifies the estimand via :func:`identify_transport_general`, evaluates
    it against the supplied data, and returns the outcome distribution keyed in ``sorted(outcome)``
    order.
    """
    doms = list(domains)
    estimand = identify_transport_general(target_graph, treatment, outcome, doms)
    if "target" not in domain_data:
        raise CausalGraphError("domain_data must include 'target'")
    nodes = target_graph.nodes
    domains_f = {name: empirical_joint(rows, nodes) for name, rows in domain_data.items()}
    exps_f = {key: empirical_joint(rows, nodes) for key, rows in (experiment_data or {}).items()}
    ctx = EvalContext(domains_f["target"], {}, domains_f, exps_f)
    factor = evaluate(estimand, ctx).condition(do)
    targets = sorted(outcome)
    factor = factor.marginalize(set(factor.variables) - set(targets)).reorder(targets)
    return dict(factor.table)


def estimate_transported_effect(
    graph: CausalGraph,
    treatment: Iterable[str],
    outcome: Iterable[str],
    selection: Iterable[str],
    source_data: Mapping[str, np.ndarray],
    target_data: Mapping[str, np.ndarray],
    *,
    do: Mapping[str, int],
) -> dict[tuple[int, ...], float]:
    """Estimate the target effect ``P*(outcome | do(treatment = do))`` from source + target data.

    Identifies the transport estimand (:func:`identify_transport`), then evaluates it with source
    c-factors read from ``source_data`` and target c-factors from ``target_data`` (both discrete
    integer columns over ``graph.nodes``). Returns the outcome distribution keyed in
    ``sorted(outcome)`` order.
    """
    estimand = identify_transport(graph, treatment, outcome, selection)
    domains = {
        "source": empirical_joint(source_data, graph.nodes),
        "target": empirical_joint(target_data, graph.nodes),
    }
    context = EvalContext(domains["target"], {}, domains, {})
    factor = evaluate(estimand, context).condition(do)
    targets = sorted(outcome)
    factor = factor.marginalize(set(factor.variables) - set(targets)).reorder(targets)
    return dict(factor.table)

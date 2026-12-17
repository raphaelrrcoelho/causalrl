"""General causal-effect identification: the ID algorithm (taxonomy Task 4).

Decide whether an interventional distribution ``P(y | do(x))`` is identifiable from observational
data in an ADMG, and if so return a do-free *estimand* — a symbolic expression over the
observational distribution that can be rendered as a formula and evaluated numerically on data.
When the effect is not identifiable the algorithm raises :class:`NotIdentifiableError`, attaching
the hedge that witnesses it.

This is the sound and complete non-parametric identification algorithm, superseding the conservative
adjustment-only slice in :mod:`causalrl.identification.criteria` for the observational case. When
surrogate experiments are available, `identify_effect_with_experiments` runs general identification
(gID): the same recursion, but a c-factor that observation cannot identify (a hedge) may instead be
obtained from an available experiment.

Faithful to:

- I. Shpitser, J. Pearl, *Identification of Joint Interventional Distributions in Recursive
  Semi-Markovian Causal Models*, AAAI 2006 (the ID algorithm and the hedge criterion).
- J. Tian, J. Pearl, *A General Identification Condition for Causal Effects*, AAAI 2002 (the
  C-component / Q-decomposition the recursion rests on, and the ``Identify`` subroutine).
- S. Lee, J. Correa, E. Bareinboim, *General Identifiability with Arbitrary Surrogate Experiments*,
  UAI 2019 (gID — obtaining hedged c-factors from available experiments).

No external code is ported; the recursion runs on our own :class:`~causalrl.graphs.CausalGraph`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Literal, overload

from causalrl._deprecation import moved_attributes
from causalrl.certify.certificate import (
    Assumption,
    Certificate,
    EstimandSpec,
    Kind,
    Provenance,
    Witness,
)
from causalrl.exceptions import CausalGraphError, NotIdentifiableError
from causalrl.graphs import graph_hash
from causalrl.graphs.causal_graph import CausalGraph
from causalrl.identification.estimand import (
    Estimand,
    Experiment,
    Joint,
    Quotient,
    marginal,
    product,
)

__all__ = [
    "Estimand",
    "c_factor_from",
    "identify_effect",
    "identify_effect_certified",
    "identify_effect_with_experiments",
    "is_gid_identifiable",
    "is_identifiable",
    "is_identifiable_effect",
]


def _topo_conditionals(
    p: Estimand, order: Sequence[str], restrict: frozenset[str]
) -> list[Estimand]:
    """``[P(V_i | predecessors) for V_i in restrict]`` from ``p``, in topological ``order``.

    Each conditional is the quotient of two marginals of ``p``: summing out the nodes after ``V_i``
    leaves ``P(V^{(i)})``; summing out from ``V_i`` onward leaves ``P(V^{(i-1)})``.
    """
    conditionals: list[Estimand] = []
    for i, node in enumerate(order):
        if node in restrict:
            after = frozenset(order[i + 1 :])
            from_node = frozenset(order[i:])
            conditionals.append(Quotient(marginal(after, p), marginal(from_node, p)))
    return conditionals


def _identify_c_factor(
    c: frozenset[str], t: frozenset[str], graph: CausalGraph, q: Estimand
) -> Estimand:
    """Tian's ``Identify``: compute the c-factor ``Q[c]`` from a known c-factor ``q = Q[t]`` (``c``
    a subset of ``t``), within ``graph`` induced on ``t``. Raises if ``Q[c]`` is not obtainable from
    ``Q[t]`` (the caller then tries another available experiment).
    """
    g_t = graph.induced_subgraph(t)
    a = frozenset(g_t.ancestors(c))
    if a == c:
        return marginal(t - c, q)
    if a == t:
        raise NotIdentifiableError(f"Q[{sorted(c)}] not obtainable from Q[{sorted(t)}]")
    g_a = graph.induced_subgraph(a)
    q_a = marginal(t - a, q)
    t_c = next(frozenset(comp) for comp in g_a.c_components() if c <= frozenset(comp))
    q_tc = product(_topo_conditionals(q_a, g_a.topological_order(), t_c))
    return _identify_c_factor(c, t_c, graph, q_tc)


def c_factor_from(
    c: frozenset[str], t: frozenset[str], graph: CausalGraph, q: Estimand
) -> Estimand:
    """Compute ``Q[c]`` from ``q = Q[t]`` for any subset ``c`` of ``t``.

    ``Identify`` assumes its domain is a single c-component, so first decompose ``G[t]`` into
    c-components, take ``Q[D]`` for the component ``D`` that contains ``c`` (Tian's c-factorization
    of ``q``), and only then run :func:`_identify_c_factor` within ``D``.
    """
    g_t = graph.induced_subgraph(t)
    d = next(frozenset(comp) for comp in g_t.c_components() if c <= frozenset(comp))
    if d == t:
        return _identify_c_factor(c, t, graph, q)
    q_d = product(_topo_conditionals(q, g_t.topological_order(), d))
    return _identify_c_factor(c, d, graph, q_d)


# --------------------------------------------------------------------------------------------------
# The ID algorithm (Shpitser & Pearl 2006).
# --------------------------------------------------------------------------------------------------
def _id(
    y: frozenset[str],
    x: frozenset[str],
    graph: CausalGraph,
    p: Estimand,
    *,
    experiments: list[frozenset[str]] | None = None,
    original: CausalGraph | None = None,
) -> Estimand:
    """The ID recursion. With ``experiments`` (a list of available intervention targets) and
    ``original`` (the top-level graph), it becomes gID: at the hedge step (6) it tries to obtain the
    needed c-factor from a surrogate experiment instead of failing. With ``experiments is None`` it
    is exactly the Shpitser-Pearl ID algorithm.
    """
    v = frozenset(graph.nodes)

    # 1. No remaining intervention: just marginalize.
    if not x:
        return marginal(v - y, p)

    # 2. Restrict to the ancestors of Y.
    an_y = frozenset(graph.ancestors(y))
    if v != an_y:
        return _id(
            y,
            x & an_y,
            graph.induced_subgraph(an_y),
            marginal(v - an_y, p),
            experiments=experiments,
            original=original,
        )

    # 3. Force unhelpful non-ancestors (in G with edges into X cut) into the intervention set.
    g_cut = graph
    for node in x:
        g_cut = g_cut.remove_incoming_edges(node)
    w = (v - x) - frozenset(g_cut.ancestors(y))
    if w:
        return _id(y, x | w, graph, p, experiments=experiments, original=original)

    # 4. Decompose G[V \ X] into C-components.
    components = [frozenset(c) for c in graph.induced_subgraph(v - x).c_components()]
    if len(components) > 1:
        terms = [
            _id(s, v - s, graph, p, experiments=experiments, original=original) for s in components
        ]
        return marginal(v - (y | x), product(terms))

    # 5. A single C-component S = V \ X.
    s = components[0]
    g_components = [frozenset(c) for c in graph.c_components()]

    # 6. The whole graph is one C-component: a hedge. ID fails here; gID tries to obtain the needed
    #    c-factor Q[S] from a surrogate experiment do(z) (Q[S] is the same original-graph quantity).
    if len(g_components) == 1:
        if experiments is not None and original is not None:
            v_original = frozenset(original.nodes)
            for z in sorted(experiments, key=len):
                t = v_original - z
                if s <= t:
                    try:
                        q_s = c_factor_from(s, t, original, Experiment(z, t))
                        return marginal(s - y, q_s)
                    except NotIdentifiableError:
                        continue
        raise NotIdentifiableError(
            f"P({sorted(y)} | do({sorted(x)})) is not identifiable: "
            f"hedge formed by C-component {sorted(s)} within {sorted(v)}",
            witness=(sorted(s), sorted(v)),
        )

    order = graph.topological_order()

    # 7. S is itself a C-component of G: factorize directly.
    if s in g_components:
        return marginal(s - y, product(_topo_conditionals(p, order, s)))

    # 8. S is strictly inside a C-component S': recurse into G[S'] with its factorization.
    s_prime = next(c for c in g_components if s < c)
    p_prime = product(_topo_conditionals(p, order, s_prime))
    return _id(
        y,
        x & s_prime,
        graph.induced_subgraph(s_prime),
        p_prime,
        experiments=experiments,
        original=original,
    )


def validate_query(
    graph: CausalGraph,
    treatment: str | Iterable[str],
    outcome: str | Iterable[str],
    *,
    also: Iterable[Iterable[str]] = (),
) -> tuple[frozenset[str], frozenset[str]]:
    """Check an effect query against ``graph`` and return ``(treatment, outcome)`` as sets.

    ``treatment`` and ``outcome`` are a node name or an iterable of them -- a string is one name,
    never its letters. Raises :class:`CausalGraphError` when a treatment, outcome or ``also`` node
    (selection variables, experiment targets) is not in the graph, when the outcome is empty, or
    when treatment and outcome overlap. Shared by every identification entry point, here and in
    transport.
    """
    x, y = as_names(treatment), as_names(outcome)
    referenced = set(x | y)
    for nodes in also:
        referenced |= set(nodes)
    unknown = referenced - set(graph.nodes)
    if unknown:
        raise CausalGraphError(f"unknown nodes: {sorted(unknown)}")
    if not y:
        raise CausalGraphError("outcome must be non-empty")
    if x & y:
        raise CausalGraphError(f"treatment and outcome overlap: {sorted(x & y)}")
    return x, y


@overload
def identify_effect(
    graph: CausalGraph,
    treatment: str | Iterable[str],
    outcome: str | Iterable[str],
    *,
    return_certificate: Literal[True] | None = ...,
) -> Certificate: ...
@overload
def identify_effect(
    graph: CausalGraph,
    treatment: str | Iterable[str],
    outcome: str | Iterable[str],
    *,
    return_certificate: Literal[False],
) -> Estimand: ...
def identify_effect(
    graph: CausalGraph,
    treatment: str | Iterable[str],
    outcome: str | Iterable[str],
    *,
    return_certificate: bool | None = None,
) -> Estimand | Certificate:
    """Return a do-free :class:`Estimand` for ``P(outcome | do(treatment))``, or raise.

    Runs the ID algorithm. Raises :class:`NotIdentifiableError` (with the witnessing hedge attached
    as ``.witness``) when the effect is not non-parametrically identifiable, and
    :class:`CausalGraphError` for malformed inputs (unknown nodes, empty outcome, or a treatment and
    outcome that overlap).

    By default it returns an ``IDENTIFIED`` :class:`Certificate` (see
    :func:`identify_effect_certified`); pass ``return_certificate=False`` for the bare
    :class:`Estimand`.
    """
    if return_certificate is None or return_certificate:
        return identify_effect_certified(graph, treatment, outcome)
    x, y = validate_query(graph, treatment, outcome)
    return _id(y, x, graph, Joint(frozenset(graph.nodes)))


def identify_effect_certified(
    graph: CausalGraph, treatment: str | Iterable[str], outcome: str | Iterable[str]
) -> Certificate:
    """`identify_effect` as an ``IDENTIFIED`` certificate; raises ``NotIdentifiableError`` if not.

    The witness carries the do-free identification formula. Identification is symbolic, so ``value``
    is ``None`` (there is no numeric estimate to report; :func:`estimate_effect` evaluates it).
    """
    treat = sorted(as_names(treatment))
    out = sorted(as_names(outcome))
    # raises NotIdentifiableError, with the witnessing hedge attached
    estimand = identify_effect(graph, treat, out, return_certificate=False)
    # An identification claim that rests on an unfalsifiable assertion must say so: the graph's
    # complete-parent declarations are not derivable from data, and dropping them silently would
    # let a certificate look exactly like one earned by the graph alone.
    declared = graph.complete_parents
    assumptions = (
        (
            Assumption(
                name="parents-complete-by-design",
                params=dict(declared),
                checkable=False,
            ),
        )
        if declared
        else ()
    )
    return Certificate(
        claim=f"P({','.join(out)} | do({','.join(treat)})) is identified",
        estimand=EstimandSpec(query="do", target="mean", domains=tuple(out)),
        kind=Kind.IDENTIFIED,
        value=None,
        alpha=None,
        assumptions=assumptions,
        method="identify_effect",
        witness=Witness(
            "id-formula", {"formula": estimand.render(), "treatment": treat, "outcome": out}
        ),
        hedge=None,
        provenance=Provenance.create(graph_hash=graph_hash(graph)),
    )


def is_identifiable(
    graph: CausalGraph,
    treatment: str | Iterable[str],
    outcome: str | Iterable[str],
    *,
    experiments: Iterable[Iterable[str]] | None = None,
) -> bool:
    """Whether ``P(outcome | do(treatment))`` is identifiable in ``graph``.

    The one identifiability predicate. ``treatment`` and ``outcome`` are a node name or a set of
    them. Without ``experiments`` the question is identification from observational data alone,
    decided by the sound and complete ID algorithm (:func:`identify_effect`); with them it is
    identification from that data plus experiments on each listed set of variables (the gID
    algorithm, :func:`identify_effect_with_experiments`). Unknown nodes, an empty outcome or an
    overlap between treatment and outcome raise :class:`CausalGraphError` rather than answering.
    """
    if experiments is None:
        return succeeds(
            lambda: identify_effect(graph, treatment, outcome, return_certificate=False)
        )
    exps = experiments
    return succeeds(lambda: identify_effect_with_experiments(graph, treatment, outcome, exps))


def as_names(nodes: str | Iterable[str]) -> frozenset[str]:
    """A single node name or an iterable of them, as a set (a string is one name, not letters)."""
    return frozenset((nodes,)) if isinstance(nodes, str) else frozenset(nodes)


def succeeds(identify: Callable[[], object]) -> bool:
    """Whether ``identify()`` returns rather than raising :class:`NotIdentifiableError`.

    The decision form of every identification routine: ``is_identifiable`` and the
    ``is_transportable_*`` predicates are this applied to the matching ``identify_*`` call.
    """
    try:
        identify()
    except NotIdentifiableError:
        return False
    return True


def is_identifiable_effect(
    graph: CausalGraph, treatment: Iterable[str], outcome: Iterable[str]
) -> bool:
    """Deprecated alias of :func:`is_identifiable` (removed in 4.0)."""
    warnings.warn(
        "is_identifiable_effect is deprecated and is removed in 4.0; use "
        "causalrl.is_identifiable(graph, treatment, outcome), which takes the same sets.",
        DeprecationWarning,
        stacklevel=2,
    )
    return is_identifiable(graph, treatment, outcome)


def identify_effect_with_experiments(
    graph: CausalGraph,
    treatment: str | Iterable[str],
    outcome: str | Iterable[str],
    experiments: Iterable[Iterable[str]],
) -> Estimand:
    """Return an :class:`Estimand` for ``P(outcome | do(treatment))`` using surrogate experiments.

    This is general identification (gID): it runs the ID recursion but, where observational data
    hits a hedge, it tries to obtain the needed c-factor from one of the available ``experiments``
    (each a set of variables you can intervene on; observational data is always available too).
    Raises :class:`NotIdentifiableError` if no combination of observational data and experiments
    identifies the effect.

    Faithful to S. Lee, J. Correa, E. Bareinboim, *General Identifiability with Arbitrary Surrogate
    Experiments*, UAI 2019, building on Tian & Pearl's c-factor identification. No code is ported.
    """
    exps = [frozenset(z) for z in experiments]
    x, y = validate_query(graph, treatment, outcome, also=exps)
    return _id(y, x, graph, Joint(frozenset(graph.nodes)), experiments=exps, original=graph)


def is_gid_identifiable(
    graph: CausalGraph,
    treatment: Iterable[str],
    outcome: Iterable[str],
    experiments: Iterable[Iterable[str]],
) -> bool:
    """Deprecated alias of :func:`is_identifiable` with ``experiments=`` (removed in 4.0)."""
    warnings.warn(
        "is_gid_identifiable is deprecated and is removed in 4.0; use "
        "causalrl.is_identifiable(graph, treatment, outcome, experiments=...).",
        DeprecationWarning,
        stacklevel=2,
    )
    return is_identifiable(graph, treatment, outcome, experiments=experiments)


# Moved in 3.1: transport identification to causalrl.transport, the discrete estimators to
# causalrl.estimate. The old names resolve, with a DeprecationWarning, until 4.0.
__getattr__ = moved_attributes(
    __name__,
    {
        "Domain": "causalrl.transport.identify",
        "identify_transport": "causalrl.transport.identify",
        "is_transportable_effect": "causalrl.transport.identify",
        "identify_transport_general": "causalrl.transport.identify",
        "is_transportable_general": "causalrl.transport.identify",
        "estimate_transport_general": "causalrl.transport.estimate",
        "estimate_transported_effect": "causalrl.transport.estimate",
        "estimate_effect": "causalrl.estimate.discrete",
        "estimate_effect_with_experiments": "causalrl.estimate.discrete",
    },
)

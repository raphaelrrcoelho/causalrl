"""Transportability identification: the ID recursion across domains whose mechanisms differ.

A :class:`Domain` names the variables whose mechanism differs from the target (each carrying an
implicit selection node) and the experiments available there. :func:`identify_transport` decides
whether ``P(y | do(x))`` in the target is computable from one source domain's observational data
plus the target's; :func:`identify_transport_general` from several domains with surrogate
experiments. Both return a do-free :class:`~causalrl.identification.estimand.Estimand` or raise
:class:`NotIdentifiableError` with a transport hedge. Each function cites the paper it follows; no
external code is ported.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from causalrl.exceptions import NotIdentifiableError
from causalrl.graphs.causal_graph import CausalGraph
from causalrl.identification.estimand import (
    DomainExperiment,
    DomainJoint,
    Estimand,
    marginal,
    product,
)
from causalrl.identification.id_algorithm import c_factor_from, succeeds, validate_query
from causalrl.transport.diagram import SelectionDiagram

__all__ = [
    "Domain",
    "identify_transport",
    "identify_transport_general",
    "is_transportable_effect",
    "is_transportable_general",
]


@dataclass(frozen=True)
class Domain:
    """A source domain relative to the target: which mechanisms differ, and what data it offers.

    ``selection`` lists the variables whose mechanism differs from the target (each carries an
    implicit selection node ``S -> v``); a c-factor transfers from this domain only if it touches no
    selection-marked variable. ``experiments`` lists intervention targets available here (each a set
    of variables that can be randomized). The target domain is always implicitly available
    observationally as a fallback, so it need not be listed.
    """

    name: str
    selection: frozenset[str] = frozenset()
    experiments: frozenset[frozenset[str]] = frozenset()


def _transfers(c: frozenset[str], selection: frozenset[str]) -> bool:
    """Whether the c-factor ``Q[c]`` is invariant from a domain with the given ``selection``.

    ``Q[c]`` is a function of the structural mechanisms of ``c``'s members only, so it equals the
    target's iff none of those members is selection-marked — exactly ``c.isdisjoint(selection)``
    (the empty selection of the implicit target always transfers). At c-factor granularity this set
    test coincides with the graphical S-admissibility criterion.
    """
    return c.isdisjoint(selection)


def _resolve_c_factor(c: frozenset[str], graph: CausalGraph, domains: Sequence[Domain]) -> Estimand:
    """Obtain ``Q[c]`` from the first domain/experiment that can supply it.

    Searches the source ``domains`` (fewest shifts first) then the implicit target as a fallback. In
    each domain that transfers ``c``, tries observational data then each surrogate experiment
    (smallest target first), reusing Tian's :func:`c_factor_from`. Raises
    :class:`NotIdentifiableError` (a transport-hedge) if no domain/experiment supplies ``Q[c]``.
    """
    v = frozenset(graph.nodes)
    ordered = [*sorted(domains, key=lambda d: len(d.selection)), Domain("target")]
    for d in ordered:
        if not _transfers(c, d.selection):
            continue
        for z in [frozenset[str](), *sorted(d.experiments, key=len)]:
            t = v - z
            if not (c <= t):
                continue
            leaf: Estimand = DomainJoint(d.name, t) if not z else DomainExperiment(d.name, z, t)
            try:
                return c_factor_from(c, t, graph, leaf)
            except NotIdentifiableError:
                continue
    raise NotIdentifiableError(
        f"c-factor Q[{sorted(c)}] is not transportable from any domain (transport-hedge)",
        witness=(sorted(c), sorted(v)),
    )


def _general_transport(
    y: frozenset[str], x: frozenset[str], graph: CausalGraph, domains: Sequence[Domain]
) -> Estimand:
    """The transportability recursion: the ID-style reductions, then each target c-factor resolved
    over all domains by :func:`_resolve_c_factor`. With a single observational source it coincides
    with the sound c-factor routing; experiments and extra domains add mz / meta power."""
    v = frozenset(graph.nodes)
    if not x:
        return marginal(v - y, DomainJoint("target", v))

    an_y = frozenset(graph.ancestors(y))
    if v != an_y:
        sub = [Domain(d.name, d.selection & an_y, d.experiments) for d in domains]
        return _general_transport(y, x & an_y, graph.induced_subgraph(an_y), sub)

    g_cut = graph
    for node in x:
        g_cut = g_cut.remove_incoming_edges(node)
    w = (v - x) - frozenset(g_cut.ancestors(y))
    if w:
        return _general_transport(y, x | w, graph, domains)

    terms = [
        _resolve_c_factor(frozenset(c), graph, domains)
        for c in graph.induced_subgraph(v - x).c_components()
    ]
    return marginal(v - (y | x), product(terms))


def _transport(
    y: frozenset[str], x: frozenset[str], graph: CausalGraph, selection: frozenset[str]
) -> Estimand:
    return _general_transport(y, x, graph, [Domain("source", selection=selection)])


def identify_transport(
    graph: CausalGraph | SelectionDiagram,
    treatment: str | Iterable[str],
    outcome: str | Iterable[str],
    selection: Iterable[str] | None = None,
) -> Estimand:
    """Return an :class:`Estimand` for the *target* effect ``P*(outcome | do(treatment))`` across a
    selection diagram, or raise :class:`NotIdentifiableError`.

    Pass a :class:`~causalrl.transport.diagram.SelectionDiagram`, or a graph plus ``selection``: the
    variables whose mechanism differs between source and target (each carries an implicit selection
    node). The target effect is decomposed into c-factors; a c-factor
    with no selection-marked variable is invariant and taken from the **source** distribution, while
    one that contains a selection-marked variable is identified from the **target**'s observational
    distribution. With an empty ``selection`` this reduces to source identification (the ID
    algorithm).

    This is the sound c-factor-routing transportability algorithm; it subsumes direct and
    S-admissible-adjustment transportability. It is not the complete sID (a c-factor identifiable
    only by combining source and target is reported as non-transportable rather than guessed).

    Faithful to J. Pearl, E. Bareinboim, *Transportability of Causal and Statistical Relations*,
    AAAI 2011 / *External Validity*, Statistical Science 2014, via Tian's c-factor decomposition.
    """
    graph, s = _diagram(graph, selection)
    x, y = validate_query(graph, treatment, outcome, also=[s])
    return _transport(y, x, graph, s)


def _diagram(
    graph: CausalGraph | SelectionDiagram, selection: Iterable[str] | None
) -> tuple[CausalGraph, frozenset[str]]:
    """``(graph, selection)`` from a selection diagram, or from a graph and explicit selection."""
    if isinstance(graph, SelectionDiagram):
        if selection is not None:
            raise TypeError("pass selection= only with a CausalGraph; a SelectionDiagram has one")
        return graph.graph, graph.selection_variables
    if selection is None:
        raise TypeError(
            "selection is required with a CausalGraph: name the variables whose mechanism differs "
            "(an empty list for none), or pass a SelectionDiagram"
        )
    return graph, frozenset(selection)


def is_transportable_effect(
    graph: CausalGraph | SelectionDiagram,
    treatment: str | Iterable[str],
    outcome: str | Iterable[str],
    selection: Iterable[str] | None = None,
) -> bool:
    """Whether the target effect ``P*(outcome | do(treatment))`` is transportable (see
    :func:`identify_transport`)."""
    return succeeds(lambda: identify_transport(graph, treatment, outcome, selection))


def identify_transport_general(
    target_graph: CausalGraph,
    treatment: str | Iterable[str],
    outcome: str | Iterable[str],
    domains: Iterable[Domain],
) -> Estimand:
    """Return an :class:`Estimand` for the target effect ``P*(outcome | do(treatment))`` combining
    one or more source ``domains`` with the target's own data, or raise
    :class:`NotIdentifiableError`.

    Generalizes :func:`identify_transport` to multiple domains (meta-transportability) and to
    surrogate experiments (mz-transportability): each target c-factor is taken from any domain whose
    mechanism for it is invariant and that can identify it from its observational or experimental
    data, with the target as the fallback. With a single observational source it coincides with
    :func:`identify_transport`; with no selection and no experiments it reduces to the ID algorithm.

    Faithful to E. Bareinboim & J. Pearl, *A General Algorithm for Deciding Transportability of
    Experimental Results* (Journal of Causal Inference 2013) and *Meta-Transportability of Causal
    Effects: A Formal Approach* (AISTATS 2013), unified via the surrogate-experiment view of S. Lee,
    J. Correa & E. Bareinboim (UAI 2019). No external code is ported.
    """
    doms = list(domains)
    referenced = [d.selection for d in doms] + [e for d in doms for e in d.experiments]
    x, y = validate_query(target_graph, treatment, outcome, also=referenced)
    return _general_transport(y, x, target_graph, doms)


def is_transportable_general(
    target_graph: CausalGraph,
    treatment: str | Iterable[str],
    outcome: str | Iterable[str],
    domains: Iterable[Domain],
) -> bool:
    """Whether ``P*(outcome | do(treatment))`` is transportable from ``domains`` (see
    :func:`identify_transport_general`)."""
    doms = list(domains)
    return succeeds(lambda: identify_transport_general(target_graph, treatment, outcome, doms))

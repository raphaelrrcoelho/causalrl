"""Graphical criteria: back-door admissibility and the parent adjustment set.

:func:`is_identifiable` lives in :mod:`causalrl.identification.id_algorithm` and is imported back
here, its home until 3.1.
"""

from __future__ import annotations

from causalrl.exceptions import NotIdentifiableError
from causalrl.graphs.causal_graph import CausalGraph
from causalrl.graphs.separation import d_separated
from causalrl.identification.id_algorithm import is_identifiable

__all__ = ["backdoor_adjustment_set", "is_backdoor_admissible", "is_identifiable"]


def backdoor_adjustment_set(graph: CausalGraph, treatment: str, outcome: str) -> set[str]:
    """Return the observed-parent back-door adjustment set for `treatment`.

    SCOPE / PRECONDITION: this returns ``parents(treatment)``, which is a valid parent
    adjustment set when the treatment is not incident to latent confounding. It does not
    implement front-door identification or the general ID/sID/gID algorithms. Graphs outside
    that supported contract raise rather than returning an invalid adjustment set.
    """
    parents = set(graph.parents(treatment))
    if graph.has_incident_bidirected_edges(treatment):
        raise NotIdentifiableError(
            "parent adjustment is unsupported when treatment has latent confounding; "
            "a front-door or general ID algorithm may be required"
        )
    return parents


def is_backdoor_admissible(graph: CausalGraph, treatment: str, outcome: str, z: set[str]) -> bool:
    """Back-door criterion: `z` has no descendant of `treatment` and blocks every back-door path
    (``treatment ⊥ outcome | z`` in the graph with `treatment`'s outgoing edges removed)."""
    if z & graph.descendants(treatment):
        return False
    underline = CausalGraph(
        [(u, v) for u, v in graph.directed_edges if u != treatment],
        graph.bidirected_edges,
        nodes=graph.nodes,
    )
    return d_separated(underline, {treatment}, {outcome}, z)

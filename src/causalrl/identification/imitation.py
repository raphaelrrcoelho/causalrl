"""Imitability: whether an expert can be imitated from demonstrations under hidden confounding.

The identification half of causal imitation learning (taxonomy Task 6): :func:`is_imitable` decides
whether an observed back-door-admissible set exists for ``action -> outcome``, and
:func:`imitation_backdoor_set` returns the smallest one. The imitators that use it are in
:mod:`causalrl.agents.imitation`.

Faithful to J. Zhang, D. Kumor, E. Bareinboim, *Causal Imitation Learning with Unobserved
Confounders*, NeurIPS 2020. No external code is ported.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations

from causalrl.exceptions import CausalGraphError
from causalrl.graphs.causal_graph import CausalGraph
from causalrl.identification.criteria import is_backdoor_admissible

__all__ = ["imitation_backdoor_set", "is_imitable"]


def imitation_backdoor_set(
    graph: CausalGraph,
    *,
    action: str,
    outcome: str,
    observable: Iterable[str],
    max_size: int = 3,
) -> frozenset[str] | None:
    """Smallest observed back-door-admissible set for ``action -> outcome``, or ``None``.

    A set ``Z ⊆ observable \\ {action, outcome}`` is admissible when it has no descendant of
    ``action`` and blocks every back-door path (``action ⊥ outcome | Z`` with ``action``'s outgoing
    edges removed). Cloning ``P(action | Z)`` then reproduces the expert's outcome distribution.
    """
    for name in (action, outcome):
        if name not in graph.nodes:
            raise CausalGraphError(f"unknown node: {name!r}")
    observed = set(observable)
    unknown = observed - set(graph.nodes)
    if unknown:
        raise CausalGraphError(f"unknown observable node(s): {sorted(unknown)}")
    candidates = sorted(observed - {action, outcome})
    for size in range(min(max_size, len(candidates)) + 1):
        for combo in combinations(candidates, size):
            z = set(combo)
            if is_backdoor_admissible(graph, action, outcome, z):
                return frozenset(z)
    return None


def is_imitable(
    graph: CausalGraph, *, action: str, outcome: str, observable: Iterable[str]
) -> bool:
    """Whether the expert is imitable: an observed back-door-admissible set exists."""
    return (
        imitation_backdoor_set(graph, action=action, outcome=outcome, observable=observable)
        is not None
    )

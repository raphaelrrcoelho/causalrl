"""The selection diagram: a causal graph plus the variables whose mechanism differs across domains.

Every transportability function takes one -- the closed-form :func:`~causalrl.transport.formula.
transport_formula` and the c-factor algorithm :func:`~causalrl.transport.identify.
identify_transport` alike.
"""

from __future__ import annotations

from dataclasses import dataclass

from causalrl.exceptions import CausalGraphError
from causalrl.graphs.causal_graph import CausalGraph
from causalrl.graphs.separation import LAT, SEL

__all__ = ["SelectionDiagram"]


@dataclass(frozen=True)
class SelectionDiagram:
    """A causal graph plus the variables whose mechanism differs between source and target.

    Each selection variable carries an implicit selection node ``S -> variable`` (Bareinboim &
    Pearl). ``selection_variables`` must be a subset of ``graph.nodes``.
    """

    graph: CausalGraph
    selection_variables: frozenset[str]

    def __post_init__(self) -> None:
        unknown = set(self.selection_variables) - set(self.graph.nodes)
        if unknown:
            raise CausalGraphError(f"selection variables not in graph: {sorted(unknown)}")
        if any(n.startswith(SEL) or n.startswith(LAT) for n in self.graph.nodes):
            raise CausalGraphError(f"node names must not start with {SEL!r} or {LAT!r}")

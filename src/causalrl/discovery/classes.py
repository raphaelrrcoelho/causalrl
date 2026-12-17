"""The equivalence-class results of discovery: :class:`CPDAG` (PC) and :class:`PAG` (FCI)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, product

from causalrl.exceptions import CausalGraphError
from causalrl.graphs.causal_graph import CausalGraph


@dataclass(frozen=True)
class CPDAG:
    """A completed partially directed acyclic graph (a Markov equivalence class)."""

    variables: tuple[str, ...]
    directed_edges: frozenset[tuple[str, str]]
    undirected_edges: frozenset[frozenset[str]]

    def to_causal_graph(self) -> CausalGraph:
        """Convert to a :class:`CausalGraph`; raises if any edge is still unoriented."""
        if self.undirected_edges:
            remaining = sorted(tuple(sorted(e)) for e in self.undirected_edges)
            raise CausalGraphError(
                f"CPDAG is not fully oriented; undirected edges remain: {remaining}"
            )
        return CausalGraph(directed_edges=sorted(self.directed_edges), nodes=list(self.variables))

    def members(self) -> list[CausalGraph]:
        """Every DAG in the equivalence class.

        Each acyclic orientation of the undirected edges that introduces no new v-structure. The
        search tries all ``2 ** k`` orientations of the ``k`` undirected edges, so its cost is
        exponential in ``k`` whatever the class size turns out to be; check
        ``len(self.undirected_edges)`` before calling it on a large CPDAG. An empty list means no
        orientation is acyclic: the directed edges already contain a cycle.
        """
        undirected = [tuple(sorted(edge)) for edge in sorted(self.undirected_edges, key=sorted)]
        base = set(self.directed_edges)
        adjacency = {frozenset(e) for e in (*base, *undirected)}
        baseline = _v_structures(base, adjacency)
        graphs: list[CausalGraph] = []
        for choice in product([False, True], repeat=len(undirected)):
            edges = set(base)
            for (a, b), reversed_ in zip(undirected, choice, strict=True):
                edges.add((b, a) if reversed_ else (a, b))
            try:
                graph = CausalGraph(directed_edges=sorted(edges), nodes=list(self.variables))
            except CausalGraphError:
                continue  # cyclic orientation
            if _v_structures(edges, adjacency) != baseline:
                continue
            graphs.append(graph)
        return graphs


def _v_structures(
    edges: set[tuple[str, str]], adjacency: set[frozenset[str]]
) -> set[tuple[str, str, str]]:
    """Unshielded colliders ``a -> c <- b`` with ``a``, ``b`` non-adjacent."""
    found: set[tuple[str, str, str]] = set()
    parents: dict[str, set[str]] = {}
    for u, v in edges:
        parents.setdefault(v, set()).add(u)
    for child, ps in parents.items():
        for a, b in combinations(sorted(ps), 2):
            if frozenset((a, b)) not in adjacency:
                found.add((a, child, b))
    return found


CIRCLE, ARROW, TAIL = "o", ">", "-"


@dataclass(frozen=True)
class PAG:
    """A partial ancestral graph: the complete Markov-equivalence class of MAGs (the FCI output).

    ``marks[(a, b)]`` is the mark on the ``b`` end of edge ``a—b`` — a circle ``o`` (undetermined by
    the equivalence class), an arrowhead ``>``, or a tail ``-``. An edge exists iff both ``(a, b)``
    and ``(b, a)`` are present. ``a -> b`` is tail-at-``a`` / arrow-at-``b``; ``a <-> b``
    (arrowheads at both ends) witnesses a latent confounder; ``a o-o b`` is fully unoriented.
    """

    variables: tuple[str, ...]
    marks: Mapping[tuple[str, str], str]

    def __post_init__(self) -> None:
        for (a, b), mark in self.marks.items():
            if mark not in (CIRCLE, ARROW, TAIL):
                raise CausalGraphError(f"invalid PAG mark {mark!r} on edge {a}-{b}")
            if (b, a) not in self.marks:
                raise CausalGraphError(f"PAG edge {a}-{b} is missing endpoint ({b!r}, {a!r})")

    def adjacent(self, a: str, b: str) -> bool:
        return (a, b) in self.marks

    def is_directed(self, a: str, b: str) -> bool:
        """Whether ``a -> b`` (tail at ``a``, arrowhead at ``b``)."""
        return self.marks.get((a, b)) == ARROW and self.marks.get((b, a)) == TAIL

    def is_bidirected(self, a: str, b: str) -> bool:
        """Whether ``a <-> b`` (arrowheads at both ends — a latent confounder)."""
        return self.marks.get((a, b)) == ARROW and self.marks.get((b, a)) == ARROW

    def edges(self) -> list[tuple[str, str, str, str]]:
        """``(a, b, mark_at_a, mark_at_b)`` for each edge, with ``a < b``."""
        out: list[tuple[str, str, str, str]] = []
        seen: set[frozenset[str]] = set()
        for a, b in self.marks:
            key = frozenset((a, b))
            if key in seen:
                continue
            seen.add(key)
            x, y = sorted((a, b))
            out.append((x, y, self.marks[(y, x)], self.marks[(x, y)]))
        return sorted(out)

    def render(self) -> str:
        left = {CIRCLE: "o", ARROW: "<", TAIL: "-"}
        right = {CIRCLE: "o", ARROW: ">", TAIL: "-"}
        return ", ".join(f"{x} {left[ma]}-{right[mb]} {y}" for x, y, ma, mb in self.edges())

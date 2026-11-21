"""The PC algorithm: skeleton by conditional-independence tests, colliders, then Meek's rules.

Faithful to P. Spirtes, C. Glymour, R. Scheines, *Causation, Prediction, and Search* (2nd ed.,
2000), and C. Meek, *Causal Inference and Causal Explanation with Background Knowledge*, UAI 1995
(orientation rules R1-R3). Assumes causal sufficiency and faithfulness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np

from causalrl.discovery.ci import independent
from causalrl.discovery.classes import CPDAG
from causalrl.exceptions import CausalGraphError
from causalrl.graphs.causal_graph import CausalGraph


def _adjacent(
    directed: set[tuple[str, str]], undirected: set[frozenset[str]], a: str, b: str
) -> bool:
    return (a, b) in directed or (b, a) in directed or frozenset((a, b)) in undirected


def _orient(
    a: str, b: str, directed: set[tuple[str, str]], undirected: set[frozenset[str]]
) -> None:
    """Orient an undirected edge ``a - b`` as ``a -> b`` (no-op if already oriented)."""
    edge = frozenset((a, b))
    if edge in undirected:
        undirected.discard(edge)
        directed.add((a, b))


def _meek_forces(
    nodes: Sequence[str],
    directed: set[tuple[str, str]],
    undirected: set[frozenset[str]],
    u: str,
    v: str,
) -> bool:
    """Whether Meek rules R1-R3 force orienting the undirected edge ``u - v`` as ``u -> v``."""
    # R1: w -> u, with w not adjacent to v, forces u -> v (avoid creating a new collider at u).
    for w in nodes:
        if (w, u) in directed and w != v and not _adjacent(directed, undirected, w, v):
            return True
    # R2: a directed path u -> w -> v forces u -> v (avoid a cycle).
    for w in nodes:
        if (u, w) in directed and (w, v) in directed:
            return True
    # R3: two non-adjacent w1, w2 with u - w1, u - w2 and w1 -> v, w2 -> v force u -> v.
    for w1, w2 in combinations(nodes, 2):
        if (
            frozenset((u, w1)) in undirected
            and frozenset((u, w2)) in undirected
            and (w1, v) in directed
            and (w2, v) in directed
            and not _adjacent(directed, undirected, w1, w2)
        ):
            return True
    return False


def apply_meek_rules(
    nodes: Sequence[str], directed: set[tuple[str, str]], undirected: set[frozenset[str]]
) -> None:
    """Repeatedly orient edges forced by Meek rules R1-R3 until no more change."""
    changed = True
    while changed:
        changed = False
        for edge in list(undirected):
            a, b = sorted(edge)
            for u, v in ((a, b), (b, a)):
                if _meek_forces(nodes, directed, undirected, u, v):
                    undirected.discard(edge)
                    directed.add((u, v))
                    changed = True
                    break


def _pair_sepset(
    data: Mapping[str, np.ndarray],
    a: str,
    b: str,
    rest: Sequence[str],
    size: int,
    threshold: float,
) -> tuple[str, ...] | None:
    """The first size-``size`` subset of ``rest`` that separates ``a`` and ``b``, or ``None``.

    A free function because it is the skeleton search's unit of work: it reads the level's
    snapshot and returns a verdict, touching no shared state.
    """
    for candidate in combinations(rest, size):
        if independent(data, a, b, candidate, threshold=threshold):
            return candidate
    return None


def pc_skeleton(
    data: Mapping[str, np.ndarray],
    nodes: Sequence[str],
    *,
    threshold: float,
    max_conditioning_size: int,
) -> tuple[dict[str, set[str]], dict[frozenset[str], tuple[str, ...]]]:
    """The PC-stable skeleton: drop ``a - b`` when some neighbour subset renders them independent.

    Returns the adjacency sets and the separating set recorded for each removed pair. Shared by
    :func:`discover` (PC) and :func:`discover_latent` (FCI).

    **Stable in the sense of Colombo & Maathuis (JMLR 2014).** The adjacency sets are snapshotted
    at the start of each conditioning-set size and every test at that level reads the snapshot, so
    removals within a level cannot change which subsets other pairs are tested against. The
    original PC updates adjacency in place, which makes the output depend on the order the
    variables happen to arrive in -- a real and well-documented instability, not a tie-break
    detail. Stability is also what makes the level parallelisable at all: with a frozen snapshot
    the pair tests are independent, whereas in-place updating makes them sequentially dependent by
    construction.

    ``n_jobs`` runs those independent pair tests on a thread pool. The counting inside
    :func:`conditional_mutual_information` is numpy sorting and binning, which releases the GIL, so
    threads help without the per-worker pickling a process pool would need. The result does not
    depend on ``n_jobs``: verdicts are collected and then applied in sorted order.
    """
    for v in nodes:
        if v not in data:
            raise CausalGraphError(f"variable not in data: {v!r}")
    adj: dict[str, set[str]] = {v: set(nodes) - {v} for v in nodes}
    sepset: dict[frozenset[str], tuple[str, ...]] = {}
    for size in range(max_conditioning_size + 1):
        snapshot = {v: frozenset(adj[v]) for v in nodes}
        jobs: list[tuple[str, str, tuple[str, ...]]] = []
        for a in sorted(nodes):
            for b in sorted(snapshot[a]):
                rest = tuple(sorted(snapshot[a] - {b}))
                if len(rest) >= size:
                    jobs.append((a, b, rest))
        if not jobs:
            break
        verdicts = [_pair_sepset(data, a, b, rest, size, threshold) for a, b, rest in jobs]
        # Applied after the whole level, in the deterministic order the jobs were built, so the
        # first separating set found for a pair wins whatever order the tests ran in.
        for (a, b, _rest), candidate in zip(jobs, verdicts, strict=True):
            if candidate is None or frozenset((a, b)) in sepset:
                continue
            adj[a].discard(b)
            adj[b].discard(a)
            sepset[frozenset((a, b))] = candidate
    return adj, sepset


def discover(
    data: Mapping[str, np.ndarray],
    variables: Sequence[str],
    *,
    threshold: float = 0.01,
    max_conditioning_size: int = 3,
) -> CPDAG:
    """Discover the CPDAG over `variables` from `data` via the PC algorithm.

    ``threshold`` is the conditional-mutual-information cutoff below which two variables are judged
    independent; ``max_conditioning_size`` caps the separating-set search.
    """
    nodes = list(variables)
    adj, sepset = pc_skeleton(
        data, nodes, threshold=threshold, max_conditioning_size=max_conditioning_size
    )

    # Orient unshielded colliders a -> c <- b (a, b non-adjacent and c not in their separating set).
    directed: set[tuple[str, str]] = set()
    undirected: set[frozenset[str]] = {frozenset((a, b)) for a in nodes for b in adj[a] if a < b}
    for c in nodes:
        for a, b in combinations(sorted(adj[c]), 2):
            if b in adj[a]:
                continue  # shielded triple
            if c not in sepset.get(frozenset((a, b)), ()):
                _orient(a, c, directed, undirected)
                _orient(b, c, directed, undirected)

    apply_meek_rules(nodes, directed, undirected)
    return CPDAG(tuple(nodes), frozenset(directed), frozenset(undirected))


def orient(cpdag: CPDAG, *, tiers: Sequence[Sequence[str]] | None = None) -> CausalGraph:
    """Orient a CPDAG's remaining undirected edges into a DAG, or refuse.

    Resolution order per undirected edge: (1) ``tiers`` — an edge between different tiers points
    from the earlier tier to the later one; (2) acyclicity — if one direction would close a cycle,
    take the other; (3) refuse. Silently picking an orientation would commit to a choice the data
    does not identify, so the third case raises and names :func:`causalrl.fit_scm_mec`, which fits
    every member of the equivalence class instead. Exception: if ``tiers`` are provided and a
    tier-forced edge would create a cycle (indicating a conflict between tiers and discovered
    structure), raises immediately with a message naming the specific colliding edges.
    """
    rank: dict[str, int] = {}
    if tiers is not None:
        for level, tier in enumerate(tiers):
            for name in tier:
                rank[name] = level
        uncovered = set(cpdag.variables) - set(rank)
        if uncovered:
            raise CausalGraphError(
                f"variable(s) {sorted(uncovered)} not covered by tiers {list(tiers)}"
            )

    directed = set(cpdag.directed_edges)
    pending = sorted(tuple(sorted(edge)) for edge in cpdag.undirected_edges)
    unresolved: list[tuple[str, str]] = []
    # Repeat: each orientation can unlock another edge through the acyclicity rule.
    while pending:
        progressed = False
        deferred: list[tuple[str, str]] = []
        for a, b in pending:
            if a in rank and b in rank and rank[a] != rank[b]:
                # Orient according to tiers, but first check that it doesn't create a cycle.
                tail, head = (a, b) if rank[a] < rank[b] else (b, a)
                cycle_path = _creates_cycle(directed, tail, head)
                if cycle_path is not None:
                    # cycle_path is [head, ...nodes..., tail], forming path head -> ... -> tail.
                    # The new edge tail -> head would close cycle: tail -> head -> ... -> tail.
                    cycle_edges = " -> ".join([tail, *cycle_path])
                    raise CausalGraphError(
                        f"tier-implied edge {tail} -> {head} would create a cycle: {cycle_edges}"
                    )
                directed.add((tail, head))
                progressed = True
                continue
            ab_ok = _creates_cycle(directed, a, b) is None
            ba_ok = _creates_cycle(directed, b, a) is None
            if ab_ok and not ba_ok:
                directed.add((a, b))
                progressed = True
            elif ba_ok and not ab_ok:
                directed.add((b, a))
                progressed = True
            else:
                deferred.append((a, b))
        if not progressed:
            unresolved = deferred
            break
        pending = deferred

    if unresolved:
        raise CausalGraphError(
            f"cannot orient edge(s) {sorted(unresolved)}: neither tiers nor acyclicity decides "
            "them. Pass tiers=..., or use fit_scm_mec to fit every member of the equivalence class."
        )
    return CausalGraph(directed_edges=sorted(directed), nodes=list(cpdag.variables))


def _creates_cycle(directed: set[tuple[str, str]], tail: str, head: str) -> list[str] | None:
    """Check if adding ``tail -> head`` would close a cycle in ``directed``.

    Returns the cycle path (nodes from ``head`` back to ``tail``) if a cycle would be created,
    or ``None`` if no cycle would result.
    """
    stack: list[list[str]] = [[head]]
    visited: set[str] = {head}
    while stack:
        path = stack.pop()
        node = path[-1]
        if node == tail:
            return path  # Path from head to tail exists; cycle is path + [tail]
        for u, v in directed:
            if u == node and v not in visited:
                visited.add(v)
                stack.append([*path, v])
    return None

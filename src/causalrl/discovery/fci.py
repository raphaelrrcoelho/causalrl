"""FCI: causal discovery allowing latent confounders (and selection bias); returns a :class:`PAG`.

The skeleton is PC's, refined by the Possible-D-SEP step; orientation applies Zhang's complete rule
set R1-R10 (J. Zhang, *On the completeness of orientation rules for causal discovery in the
presence of latent confounders and selection bias*, AIJ 2008)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations, pairwise

import numpy as np

from causalrl.discovery.ci import independent
from causalrl.discovery.classes import (
    ARROW,
    CIRCLE,
    PAG,
    TAIL,
)
from causalrl.discovery.pc import pc_skeleton


# FCI: causal discovery allowing latent confounders (and selection bias). Returns a PAG.
# --------------------------------------------------------------------------------------------------
def _pag_neighbors(marks: Mapping[tuple[str, str], str], a: str) -> set[str]:
    return {b for (x, b) in marks if x == a}


def _orient_colliders(
    marks: dict[tuple[str, str], str],
    nodes: Sequence[str],
    sepset: Mapping[frozenset[str], tuple[str, ...]],
) -> None:
    """Orient every unshielded collider ``a *-> b <-* c`` (arrowheads at ``b``)."""
    for b in nodes:
        for a, c in combinations(sorted(_pag_neighbors(marks, b)), 2):
            if (a, c) in marks:  # shielded triple
                continue
            if b not in sepset.get(frozenset((a, c)), ()):
                marks[(a, b)] = ARROW
                marks[(c, b)] = ARROW


def _possible_d_sep(a: str, marks: Mapping[tuple[str, str], str]) -> set[str]:
    """Possible-D-SEP(``a``): every ``V`` reachable from ``a`` by a path on which each consecutive
    triple ``<X, Y, Z>`` has ``Y`` a collider *or* forms a triangle (Spirtes et al.)."""
    pds: set[str] = set(_pag_neighbors(marks, a))
    stack: list[tuple[str, str]] = [(a, b) for b in _pag_neighbors(marks, a)]
    visited: set[tuple[str, str]] = set()
    while stack:
        prev, cur = stack.pop()
        if (prev, cur) in visited:
            continue
        visited.add((prev, cur))
        for nxt in _pag_neighbors(marks, cur):
            if nxt == prev:
                continue
            collider = marks.get((prev, cur)) == ARROW and marks.get((nxt, cur)) == ARROW
            triangle = (prev, nxt) in marks
            if collider or triangle:
                if nxt != a:
                    pds.add(nxt)
                stack.append((cur, nxt))
    pds.discard(a)
    return pds


def _refine_skeleton_pds(
    data: Mapping[str, np.ndarray],
    marks: dict[tuple[str, str], str],
    sepset: dict[frozenset[str], tuple[str, ...]],
    nodes: Sequence[str],
    *,
    threshold: float,
    max_conditioning_size: int,
) -> None:
    """FCI Phase II: drop ``a - b`` when a subset of Possible-D-SEP renders them independent."""
    for a in list(nodes):
        for b in sorted(_pag_neighbors(marks, a)):
            if (a, b) not in marks:
                continue
            pds = sorted(_possible_d_sep(a, marks) - {a, b})
            removed = False
            for size in range(min(max_conditioning_size, len(pds)) + 1):
                for cond in combinations(pds, size):
                    if independent(data, a, b, cond, threshold=threshold):
                        marks.pop((a, b), None)
                        marks.pop((b, a), None)
                        sepset[frozenset((a, b))] = cond
                        removed = True
                        break
                if removed:
                    break


def _rule1(marks: dict[tuple[str, str], str]) -> bool:
    """R1: ``a *-> b o-* c`` with ``a, c`` non-adjacent forces ``b -> c``."""
    changed = False
    for a, b in list(marks):
        if marks.get((a, b)) != ARROW:
            continue
        for c in _pag_neighbors(marks, b):
            if c == a or (a, c) in marks or marks.get((c, b)) != CIRCLE:
                continue
            marks[(c, b)] = TAIL
            marks[(b, c)] = ARROW
            changed = True
    return changed


def _rule2(marks: dict[tuple[str, str], str]) -> bool:
    """R2: ``a -> b *-> c`` or ``a *-> b -> c`` with ``a *-o c`` forces an arrowhead at ``c``."""
    changed = False
    for (a, c), mark in list(marks.items()):
        if mark != CIRCLE:
            continue
        for b in _pag_neighbors(marks, a):
            if b == c or (b, c) not in marks:
                continue
            into_c = marks.get((b, c)) == ARROW
            chain1 = marks.get((a, b)) == ARROW and marks.get((b, a)) == TAIL and into_c
            chain2 = marks.get((a, b)) == ARROW and into_c and marks.get((c, b)) == TAIL
            if chain1 or chain2:
                marks[(a, c)] = ARROW
                changed = True
                break
    return changed


def _rule3(marks: dict[tuple[str, str], str]) -> bool:
    """R3: ``a *-> b <-* c`` with ``a *-o d o-* c`` (``a,c`` non-adjacent) and ``d *-o b`` forces
    ``d *-> b``."""
    changed = False
    for b in {b for _, b in marks}:
        into_b = [x for x in _pag_neighbors(marks, b) if marks.get((x, b)) == ARROW]
        for d in _pag_neighbors(marks, b):
            if marks.get((d, b)) != CIRCLE:
                continue
            for a, c in combinations(sorted(into_b), 2):
                if (a, c) in marks or a == d or c == d:
                    continue
                if marks.get((a, d)) == CIRCLE and marks.get((c, d)) == CIRCLE:
                    marks[(d, b)] = ARROW
                    changed = True
                    break
    return changed


def _discriminating_path(marks: dict[tuple[str, str], str], b: str, c: str) -> list[str] | None:
    """A discriminating path ``<theta, ..., a, b, c>`` for ``b``, or ``None``.

    Vertices strictly between ``theta`` and ``b`` are colliders on the path and parents of ``c``;
    ``theta`` is not adjacent to ``c``.
    """
    for a in _pag_neighbors(marks, b):
        if a == c or marks.get((b, a)) != ARROW:  # need b *-> a
            continue
        if not (marks.get((a, c)) == ARROW and marks.get((c, a)) == TAIL):  # need a -> c
            continue
        stack: list[list[str]] = [[a, b, c]]
        while stack:
            path = stack.pop()
            head = path[0]
            for theta in _pag_neighbors(marks, head):
                if theta in path or marks.get((theta, head)) != ARROW:  # need theta *-> head
                    continue
                if (theta, c) not in marks:
                    return [theta, *path]  # theta non-adjacent to c: discriminating
                if marks.get((theta, c)) == ARROW and marks.get((c, theta)) == TAIL:
                    stack.append([theta, *path])  # theta -> c: keep extending
    return None


def _uncovered_paths(
    marks: dict[tuple[str, str], str], start: str, end: str, *, circle: bool
) -> list[list[str]]:
    """Uncovered paths ``start … end`` that are circle paths (every edge ``o-o``) when ``circle``,
    else potentially-directed (no arrowhead at the tail-side node of each step)."""
    results: list[list[str]] = []

    def step_ok(u: str, w: str) -> bool:
        if circle:
            return marks.get((u, w)) == CIRCLE and marks.get((w, u)) == CIRCLE
        return marks.get((w, u)) != ARROW  # no arrowhead at u: orientable u -> w

    def dfs(path: list[str]) -> None:
        u = path[-1]
        for w in _pag_neighbors(marks, u):
            if w in path or not step_ok(u, w):
                continue
            if len(path) >= 2 and (path[-2], w) in marks:  # uncovered triple
                continue
            extended = [*path, w]
            if w == end:
                results.append(extended)
            else:
                dfs(extended)

    dfs([start])
    return results


def _rule4(
    marks: dict[tuple[str, str], str], sepset: Mapping[frozenset[str], tuple[str, ...]]
) -> bool:
    """R4: a discriminating path for ``b`` ending ``a, b, c`` with ``b o-* c`` orients ``b -> c`` if
    ``b`` is in the separating set, else ``a <-> b <-> c``."""
    changed = False
    for (c, b), mark in list(marks.items()):
        if mark != CIRCLE:
            continue
        path = _discriminating_path(marks, b, c)
        if path is None:
            continue
        theta, a = path[0], path[-3]
        if b in sepset.get(frozenset((theta, c)), ()):
            marks[(c, b)], marks[(b, c)] = TAIL, ARROW
        else:
            marks[(a, b)] = marks[(b, a)] = marks[(b, c)] = marks[(c, b)] = ARROW
        changed = True
    return changed


def _rule5(marks: dict[tuple[str, str], str]) -> bool:
    """R5: ``a o-o b`` with an uncovered circle path between them (suitable endpoints non-adjacent)
    makes ``a - b`` and every edge on the path undirected (selection bias)."""
    changed = False
    for (a, b), mark in list(marks.items()):
        if a >= b or not (mark == CIRCLE and marks.get((b, a)) == CIRCLE):
            continue
        for path in _uncovered_paths(marks, a, b, circle=True):
            if len(path) < 4:
                continue
            gamma, theta = path[1], path[-2]
            if (a, theta) in marks or (b, gamma) in marks:
                continue
            marks[(a, b)] = marks[(b, a)] = TAIL
            for u, v in pairwise(path):
                marks[(u, v)] = marks[(v, u)] = TAIL
            changed = True
            break
    return changed


def _rule6(marks: dict[tuple[str, str], str]) -> bool:
    """R6: ``a - b o-* c`` (``a - b`` undirected) forces a tail at ``b`` on ``b - c``."""
    changed = False
    for (c, b), mark in list(marks.items()):
        if mark != CIRCLE:
            continue
        for a in _pag_neighbors(marks, b):
            if a != c and marks.get((a, b)) == TAIL and marks.get((b, a)) == TAIL:
                marks[(c, b)] = TAIL
                changed = True
                break
    return changed


def _rule7(marks: dict[tuple[str, str], str]) -> bool:
    """R7: ``a -o b o-* c`` with ``a, c`` non-adjacent forces a tail at ``b`` on ``b - c``."""
    changed = False
    for (g, b), mark in list(marks.items()):
        if mark != CIRCLE:
            continue
        for a in _pag_neighbors(marks, b):
            if a == g or (a, g) in marks:
                continue
            if marks.get((b, a)) == TAIL and marks.get((a, b)) == CIRCLE:  # a -o b
                marks[(g, b)] = TAIL
                changed = True
                break
    return changed


def _rule8(marks: dict[tuple[str, str], str]) -> bool:
    """R8: ``a -> b -> c`` or ``a -o b -> c`` with ``a o-> c`` forces a tail at ``a``."""
    changed = False
    for (a, c), mark in list(marks.items()):
        if not (mark == ARROW and marks.get((c, a)) == CIRCLE):  # a o-> c
            continue
        for b in _pag_neighbors(marks, a):
            if b == c or (b, c) not in marks:
                continue
            a_to_b = marks.get((a, b)) == ARROW and marks.get((b, a)) == TAIL
            a_circ_b = marks.get((b, a)) == TAIL and marks.get((a, b)) == CIRCLE
            b_to_c = marks.get((b, c)) == ARROW and marks.get((c, b)) == TAIL
            if (a_to_b or a_circ_b) and b_to_c:
                marks[(c, a)] = TAIL
                changed = True
                break
    return changed


def _rule9(marks: dict[tuple[str, str], str]) -> bool:
    """R9: ``a o-> c`` with an uncovered potentially-directed path ``a, b, ..., c`` where ``b`` is
    non-adjacent to ``c`` forces a tail at ``a``."""
    changed = False
    for (a, c), mark in list(marks.items()):
        if not (mark == ARROW and marks.get((c, a)) == CIRCLE):
            continue
        for path in _uncovered_paths(marks, a, c, circle=False):
            if len(path) >= 3 and (path[1], c) not in marks:
                marks[(c, a)] = TAIL
                changed = True
                break
    return changed


def _rule10(marks: dict[tuple[str, str], str]) -> bool:
    """R10: ``a o-> c`` with parents ``b -> c <- d`` and uncovered p.d. paths ``a..b``, ``a..d``
    whose first steps are distinct and non-adjacent forces a tail at ``a`` (``a -> c``)."""
    changed = False
    for (a, c), mark in list(marks.items()):
        if not (mark == ARROW and marks.get((c, a)) == CIRCLE):
            continue
        parents = [
            p
            for p in _pag_neighbors(marks, c)
            if marks.get((p, c)) == ARROW and marks.get((c, p)) == TAIL
        ]
        oriented = False
        for beta, delta in combinations(parents, 2):
            paths_b = [p for p in _uncovered_paths(marks, a, beta, circle=False) if len(p) >= 2]
            paths_d = [p for p in _uncovered_paths(marks, a, delta, circle=False) if len(p) >= 2]
            for p1 in paths_b:
                for p2 in paths_d:
                    if p1[1] != p2[1] and (p1[1], p2[1]) not in marks:
                        marks[(c, a)] = TAIL
                        oriented = True
                        break
                if oriented:
                    break
            if oriented:
                break
        changed = changed or oriented
    return changed


def _apply_fci_rules(
    marks: dict[tuple[str, str], str], sepset: Mapping[frozenset[str], tuple[str, ...]]
) -> None:
    """Apply the complete FCI orientation rules R1-R10 (Zhang 2008) to a fixpoint."""
    rules = (
        lambda: _rule1(marks),
        lambda: _rule2(marks),
        lambda: _rule3(marks),
        lambda: _rule4(marks, sepset),
        lambda: _rule5(marks),
        lambda: _rule6(marks),
        lambda: _rule7(marks),
        lambda: _rule8(marks),
        lambda: _rule9(marks),
        lambda: _rule10(marks),
    )
    changed = True
    while changed:
        changed = False
        for rule in rules:
            if rule():
                changed = True


def discover_latent(
    data: Mapping[str, np.ndarray],
    variables: Sequence[str],
    *,
    threshold: float = 0.01,
    max_conditioning_size: int = 3,
) -> PAG:
    """Discover a PAG over ``variables`` from ``data`` via the FCI algorithm (allows latents).

    Unlike :func:`discover`, FCI does not assume causal sufficiency: it learns the PC skeleton, then
    refines it with the Possible-D-SEP step (sound under latent confounders), re-orients unshielded
    colliders, and applies the complete orientation rules R1-R10 (Zhang 2008 — sound and complete
    for latent confounders and selection bias). The result is a :class:`PAG`: ``a <-> b``
    witnesses a latent confounder; a circle endpoint is undetermined by the equivalence class.

    ``threshold`` and ``max_conditioning_size`` mirror :func:`discover`.
    """
    nodes = list(variables)
    adj, sepset = pc_skeleton(
        data, nodes, threshold=threshold, max_conditioning_size=max_conditioning_size
    )
    marks: dict[tuple[str, str], str] = {}
    for a in nodes:
        for b in adj[a]:
            marks[(a, b)] = CIRCLE
    _orient_colliders(marks, nodes, sepset)
    _refine_skeleton_pds(
        data, marks, sepset, nodes, threshold=threshold, max_conditioning_size=max_conditioning_size
    )
    for key in marks:
        marks[key] = CIRCLE
    _orient_colliders(marks, nodes, sepset)
    _apply_fci_rules(marks, sepset)
    return PAG(tuple(nodes), marks)

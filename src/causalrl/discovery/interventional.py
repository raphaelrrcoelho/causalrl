"""Interventional discovery: orient the observational skeleton further with experiments.

Faithful to A. Hauser, P. Buehlmann, *Characterization and Greedy Learning of Interventional Markov
Equivalence Classes of DAGs*, JMLR 2012, and the invariance principle of J. Peters, P. Buehlmann,
N. Meinshausen, *Causal Inference using Invariant Prediction*, JRSS-B 2016."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from causalrl._codes import integer_codes
from causalrl.discovery.classes import CPDAG
from causalrl.discovery.pc import apply_meek_rules, discover
from causalrl.exceptions import CausalGraphError


def _empirical_pmf(column: np.ndarray) -> dict[int, float]:
    counts: dict[int, int] = defaultdict(int)
    for value in column.tolist():
        counts[value] += 1
    n = len(column)
    return {k: c / n for k, c in counts.items()}


def _total_variation(a: np.ndarray, b: np.ndarray) -> float:
    """Total-variation distance between the empirical marginals of two integer samples."""
    pa, pb = _empirical_pmf(a), _empirical_pmf(b)
    return 0.5 * sum(abs(pa.get(v, 0.0) - pb.get(v, 0.0)) for v in set(pa) | set(pb))


def discover_interventional(
    observational: Mapping[str, np.ndarray],
    interventions: Mapping[str, Mapping[str, np.ndarray]],
    variables: Sequence[str],
    *,
    threshold: float = 0.01,
    shift_threshold: float = 0.05,
    max_conditioning_size: int = 3,
    min_interventional_samples: int = 20,
) -> CPDAG:
    """Discover the interventional essential graph from observational and experimental data.

    Runs the observational PC algorithm (:func:`discover`), then orients the edges incident to each
    intervention target by the invariance principle: under a perfect intervention ``do(T)`` a
    *child* of ``T`` shifts its marginal, while a *parent* (a non-descendant) stays invariant. Each
    incident edge ``T - B`` is oriented ``T -> B`` if ``B`` shifts and ``B -> T`` if not; Meek's
    rules R1-R3 then propagate the new orientations, so the result refines the observational CPDAG
    toward the true DAG as more targets are experimented on.

    ``interventions`` maps each intervened target ``T`` to a dataset drawn from ``do(T)`` (a perfect
    intervention covering every variable in ``variables``). ``shift_threshold`` is the
    total-variation cutoff above which an endpoint's marginal is judged to have shifted.

    ``min_interventional_samples`` is the smallest per-target sample this will orient from; below it
    the call raises rather than guessing. The shift test is an empirical total variation, so a tiny
    sample clears any threshold by chance and an empty one clears it *unconditionally* — orienting
    every incident edge from no evidence at all. Lower it only if you accept orientations backed by
    that little data.
    """
    nodes = list(variables)
    cpdag = discover(
        observational, nodes, threshold=threshold, max_conditioning_size=max_conditioning_size
    )
    directed = set(cpdag.directed_edges)
    undirected = set(cpdag.undirected_edges)

    for target, idata in interventions.items():
        if target not in nodes:
            raise CausalGraphError(f"intervention target not in variables: {target!r}")
        # Refuse to orient from a sample too small to carry the invariance signal. The marginal
        # shift test is an empirical total variation, and on an empty column the pmf is {} so the
        # distance to ANY observational marginal is 0.5 -- ten times the default threshold. An
        # empty do-sample would therefore orient every edge incident to `target` from zero data,
        # and Meek's rules would propagate outward from those fabricated orientations. A single
        # sample is barely better: its pmf is a point mass, so the distance is 1 - p_obs(v), which
        # clears the threshold for almost any value. Orienting an edge is a causal claim; it needs
        # evidence, and silently manufacturing one from no data is the failure this library exists
        # to prevent.
        observed = min((len(column) for column in idata.values()), default=0)
        if observed < min_interventional_samples:
            raise CausalGraphError(
                f"intervention target {target!r} has only {observed} sample(s), below "
                f"min_interventional_samples={min_interventional_samples}. The marginal-shift "
                f"test cannot distinguish a real interventional shift from sampling noise at "
                f"this size, and on an empty sample it reports a maximal shift regardless of "
                f"the data. Collect more samples under do({target}), drop the target, or lower "
                f"min_interventional_samples if you accept orientations backed by this little "
                f"evidence."
            )
        for edge in list(undirected):
            if target not in edge:
                continue
            other = next(iter(edge - {target}))
            if other not in observational or other not in idata:
                raise CausalGraphError(f"variable not in data: {other!r}")
            shifted = (
                _total_variation(
                    integer_codes(observational[other], other), integer_codes(idata[other], other)
                )
                >= shift_threshold
            )
            undirected.discard(edge)
            directed.add((target, other) if shifted else (other, target))

    apply_meek_rules(nodes, directed, undirected)
    return CPDAG(tuple(nodes), frozenset(directed), frozenset(undirected))

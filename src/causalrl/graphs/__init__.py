"""Causal graphs: the :class:`CausalGraph` type every other package builds on, plus hashing.

A leaf package -- it imports nothing else from :mod:`causalrl` but the exceptions -- so any module
may depend on it. :class:`CausalGraph` lives in :mod:`.causal_graph` (moved here from
``causalrl.scm.graph`` in 3.1.0; the old path is a deprecated alias) and :func:`graph_hash`, the
certificate-provenance fingerprint, in :mod:`.hashing`.
"""

from __future__ import annotations

from causalrl.graphs.causal_graph import CausalGraph
from causalrl.graphs.hashing import graph_hash

__all__ = ["CausalGraph", "graph_hash"]

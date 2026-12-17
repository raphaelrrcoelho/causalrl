"""Constraint-based causal discovery (taxonomy Task 5).

Learn the causal structure (a CPDAG) from discrete observational data with the PC algorithm, then
hand the result to the rest of the library for causal planning. Conditional independence is tested
by thresholded conditional mutual information (numpy only — the project has no SciPy dependency).

Faithful to:

- P. Spirtes, C. Glymour, R. Scheines, *Causation, Prediction, and Search* (2nd ed., 2000) — the
  PC algorithm (skeleton via CI tests, then collider orientation).
- C. Meek, *Causal Inference and Causal Explanation with Background Knowledge*, UAI 1995 — the
  orientation rules R1-R3.

When interventional data is also available, :func:`discover_interventional` combines the
observational (L1) skeleton with experiments (L2) and orients further toward the *interventional*
essential graph, faithful to:

- A. Hauser, P. Buehlmann, *Characterization and Greedy Learning of Interventional Markov
  Equivalence Classes of DAGs*, JMLR 2012 (interventional Markov equivalence / I-essential graphs).
- J. Peters, P. Buehlmann, N. Meinshausen, *Causal Inference using Invariant Prediction*, JRSS-B
  2016 (the invariance principle that orients edges incident to an intervention target).

Assumes causal sufficiency (no latent confounders) and faithfulness; returns the (interventional)
Markov-equivalence class (CPDAG), which may leave some edges unoriented. No external code is ported.

The package is split by algorithm -- :mod:`.ci` (the conditional-independence test),
:mod:`.classes` (``CPDAG`` / ``PAG``), :mod:`.pc`, :mod:`.interventional` and :mod:`.fci` -- and
re-exports the public surface here, so ``from causalrl.discovery import discover`` is unchanged.
"""

from causalrl.discovery.ci import conditional_mutual_information
from causalrl.discovery.classes import CPDAG, PAG
from causalrl.discovery.fci import discover_latent
from causalrl.discovery.interventional import discover_interventional
from causalrl.discovery.pc import discover, orient

__all__ = [
    "CPDAG",
    "PAG",
    "conditional_mutual_information",
    "discover",
    "discover_interventional",
    "discover_latent",
    "orient",
]

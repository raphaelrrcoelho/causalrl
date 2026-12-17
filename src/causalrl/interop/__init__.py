"""Adapters to and from third-party libraries.

DoWhy and EconML estimates into the :class:`~causalrl.bounds.decision.PolicyValueContrast` seam
(:mod:`.dowhy`, :mod:`.econml`); d3rlpy datasets and fitted-Q evaluation (:mod:`.d3rlpy`);
Causal-Gymnasium and PettingZoo environments into causalrl's logs (:mod:`.causal_gym`,
:mod:`.pettingzoo`); simulation-based-inference posteriors into regimes (:mod:`.sbi_numpyro`).
Each adapter imports its third-party library inside the function, so importing ``causalrl`` -- or
this subpackage -- never requires any of them. Install them with the ``causalrl[interop]`` /
``causalrl[scale]`` extras.

Every public name whose home module lives here is re-exported, lazily: a name's module is imported
on first access, so importing this package costs nothing (and, for the torch-backed modules, does
not import PyTorch). ``causalrl`` itself is the canonical import; this is the second spelling a
caller reasonably reaches for. The list is generated from the top-level table by
``tools/sync_exports.py``.
"""

from typing import TYPE_CHECKING as _TYPE_CHECKING

from causalrl._lazy import lazy_namespace

# BEGIN GENERATED NAMESPACE (tools/sync_exports.py)
_EXPORTS: dict[str, tuple[str, str]] = {
    "from_causal_gym": ("causalrl.interop.causal_gym", "from_causal_gym"),
    "certify_fqe": ("causalrl.interop.d3rlpy", "certify_fqe"),
    "policy_actions": ("causalrl.interop.d3rlpy", "policy_actions"),
    "pettingzoo_to_trajectory_log": ("causalrl.interop.pettingzoo", "pettingzoo_to_trajectory_log"),
    "PosteriorRegimeSampler": ("causalrl.interop.sbi_numpyro", "PosteriorRegimeSampler"),
    "across_regimes": ("causalrl.interop.sbi_numpyro", "across_regimes"),
    "regimes_from_posterior": ("causalrl.interop.sbi_numpyro", "regimes_from_posterior"),
}

__all__ = [
    "PosteriorRegimeSampler",
    "across_regimes",
    "certify_fqe",
    "from_causal_gym",
    "pettingzoo_to_trajectory_log",
    "policy_actions",
    "regimes_from_posterior",
]

if _TYPE_CHECKING:
    from causalrl.interop.causal_gym import from_causal_gym as from_causal_gym
    from causalrl.interop.d3rlpy import certify_fqe as certify_fqe
    from causalrl.interop.d3rlpy import policy_actions as policy_actions
    from causalrl.interop.pettingzoo import (
        pettingzoo_to_trajectory_log as pettingzoo_to_trajectory_log,
    )
    from causalrl.interop.sbi_numpyro import PosteriorRegimeSampler as PosteriorRegimeSampler
    from causalrl.interop.sbi_numpyro import across_regimes as across_regimes
    from causalrl.interop.sbi_numpyro import regimes_from_posterior as regimes_from_posterior
# END GENERATED NAMESPACE

__getattr__, __dir__ = lazy_namespace(__name__, _EXPORTS)

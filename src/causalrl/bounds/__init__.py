"""Bounds: what a causal quantity can be when the data cannot pin it to a point.

The partial-identification home. :mod:`.partial` holds the identification-side kernels --
:class:`Interval`, :func:`manski_bounds`, :func:`tipping_gamma`, the pivotality certificate and the
mutual-information confounding-bias bounds (moved here from ``causalrl.identification.bounds`` in
3.1.0; the old path is a deprecated alias). :mod:`.continuous` adds estimated-propensity MSM bounds,
:mod:`.streaming` the out-of-core variant. The value-side MSM family a policy is scored with lives
in :mod:`causalrl.ope.bounds` and is re-exported here, so a reader looking for "the bounds" finds
all of them.

Names resolve lazily: :mod:`causalrl.ope.bounds` imports :mod:`.partial`, which executes *this*
module first, and :mod:`.continuous` imports :mod:`causalrl.ope.bounds` back. Binding them eagerly
here would close that loop into an ImportError on some import orders.
"""

from __future__ import annotations

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # for type checkers / IDEs only; not executed at runtime
    from causalrl.bounds.continuous import certify_sensitivity_bounds, msm_sensitivity_bounds
    from causalrl.bounds.partial import Interval, manski_bounds, tipping_gamma
    from causalrl.bounds.streaming import stream_msm_bounds
    from causalrl.ope.bounds import (
        causal_q_bounds,
        ipw_sensitivity_bounds,
        msm_contribution_bounds,
        msm_per_step_bounds,
        msm_policy_value_bounds,
        msm_stratified_bounds,
    )

_LAZY: dict[str, str] = {
    "Interval": "causalrl.bounds.partial",
    "manski_bounds": "causalrl.bounds.partial",
    "tipping_gamma": "causalrl.bounds.partial",
    "certify_sensitivity_bounds": "causalrl.bounds.continuous",
    "msm_sensitivity_bounds": "causalrl.bounds.continuous",
    "stream_msm_bounds": "causalrl.bounds.streaming",
    "causal_q_bounds": "causalrl.ope.bounds",
    "ipw_sensitivity_bounds": "causalrl.ope.bounds",
    "msm_contribution_bounds": "causalrl.ope.bounds",
    "msm_per_step_bounds": "causalrl.ope.bounds",
    "msm_policy_value_bounds": "causalrl.ope.bounds",
    "msm_stratified_bounds": "causalrl.ope.bounds",
}


def __getattr__(name: str) -> object:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'causalrl.bounds' has no attribute {name!r}")
    value = getattr(_import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "Interval",
    "causal_q_bounds",
    "certify_sensitivity_bounds",
    "ipw_sensitivity_bounds",
    "manski_bounds",
    "msm_contribution_bounds",
    "msm_per_step_bounds",
    "msm_policy_value_bounds",
    "msm_sensitivity_bounds",
    "msm_stratified_bounds",
    "stream_msm_bounds",
    "tipping_gamma",
]

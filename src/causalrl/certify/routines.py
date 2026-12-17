"""Former home of the ``*_certified`` routines, kept so existing imports keep working.

Each routine now lives next to the kernel it wraps -- :func:`identify_effect_certified` in
:mod:`causalrl.identification.id_algorithm`, the two sensitivity-bound routines in
:mod:`causalrl.ope.bounds` -- so the kernels no longer import back into this package.
"""

from __future__ import annotations

from causalrl.identification.id_algorithm import identify_effect_certified
from causalrl.ope.bounds import ipw_sensitivity_bounds_certified, msm_policy_value_bounds_certified

__all__ = [
    "identify_effect_certified",
    "ipw_sensitivity_bounds_certified",
    "msm_policy_value_bounds_certified",
]

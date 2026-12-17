"""The unified certificate: one serializable :class:`Certificate` type and its parts.

Every inferential routine returns a :class:`Certificate`, and every older result type that carries
a verdict converts into one through ``to_certificate()`` (:func:`as_certificate` dispatches on it).
This package depends only on :mod:`causalrl.bounds.partial`; the routines that *produce*
certificates live with their kernels and import it, never the other way round.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from causalrl.certify.adapters import as_certificate
from causalrl.certify.certificate import (
    Assumption,
    Certificate,
    EstimandSpec,
    Hedge,
    Kind,
    Provenance,
    SupportsCertificate,
    Witness,
)

if TYPE_CHECKING:
    from causalrl.certify.routines import (
        identify_effect_certified,
        ipw_sensitivity_bounds_certified,
        msm_policy_value_bounds_certified,
    )

__all__ = [
    "Assumption",
    "Certificate",
    "EstimandSpec",
    "Hedge",
    "Kind",
    "Provenance",
    "SupportsCertificate",
    "Witness",
    "as_certificate",
    "identify_effect_certified",
    "ipw_sensitivity_bounds_certified",
    "msm_policy_value_bounds_certified",
]

_ROUTINES = frozenset(
    {
        "identify_effect_certified",
        "ipw_sensitivity_bounds_certified",
        "msm_policy_value_bounds_certified",
    }
)


def __getattr__(name: str) -> object:
    # Loaded on first use: the routines import the kernels, which import this package.
    if name in _ROUTINES:
        from causalrl.certify import routines

        return getattr(routines, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

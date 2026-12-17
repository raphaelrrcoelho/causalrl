"""Deprecated: split in 3.1.0 into :mod:`causalrl.agents.backdoor` (the back-door planners) and
:mod:`causalrl.agents.certified` (:class:`CertifiedPolicyAgent`); removed in 4.0.
"""

from causalrl._deprecation import moved_attributes

__getattr__ = moved_attributes(
    __name__,
    {
        "BackdoorAdjustedAgent": "causalrl.agents.backdoor",
        "DiscoveryBackdoorAgent": "causalrl.agents.backdoor",
        "FunctionApproxBackdoorAgent": "causalrl.agents.backdoor",
        "GFormulaBackdoorAgent": "causalrl.agents.backdoor",
        "TransportBackdoorAgent": "causalrl.agents.backdoor",
        "CertifiedPolicyAgent": "causalrl.agents.certified",
    },
)

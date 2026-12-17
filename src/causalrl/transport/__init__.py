"""Transportability: carry a causal conclusion from the domain it was learned in to another.

One home for the whole question, from decision to estimate to deployment guarantee:

* :mod:`.formula` -- *can* it be transported? The selection-diagram decision
  (:func:`transport_formula`, :func:`is_transportable`, :class:`SelectionDiagram`) and the
  SCM-based :func:`transported_effect`. Torch-free at import.
* :mod:`.estimate` -- the transported mean from source/target data, as a unified
  :class:`~causalrl.certify.certificate.Certificate` (:func:`certify_transported_effect`).
* :mod:`.localize` -- *which* mechanisms shifted between regimes (:func:`localize_mechanism_shift`).
* :mod:`.regret` -- a transfer-regret bound and abstention mask for a policy deployed across the
  shift (:func:`transport_regret_certificate`).

``formula`` and ``regret`` moved here from ``causalrl.identification.transport`` /
``causalrl.identification.transport_regret`` in 3.1.0; the old paths are deprecated aliases.
"""

from causalrl.transport.diagram import SelectionDiagram
from causalrl.transport.estimate import (
    certify_transported_effect,
    certify_transported_policy_value,
    transport_gcomp,
    transport_sequential_gcomp,
)
from causalrl.transport.formula import (
    TransportFormula,
    is_transportable,
    transport_estimand,
    transport_formula,
    transported_effect,
)
from causalrl.transport.localize import MechanismShift, ShiftReport, localize_mechanism_shift
from causalrl.transport.regret import (
    TransportRegretCertificate,
    decision_abstain_mask,
    decision_flip_rate,
    transport_regret_certificate,
)

__all__ = [
    "MechanismShift",
    "SelectionDiagram",
    "ShiftReport",
    "TransportFormula",
    "TransportRegretCertificate",
    "certify_transported_effect",
    "certify_transported_policy_value",
    "decision_abstain_mask",
    "decision_flip_rate",
    "is_transportable",
    "localize_mechanism_shift",
    "transport_estimand",
    "transport_formula",
    "transport_gcomp",
    "transport_regret_certificate",
    "transport_sequential_gcomp",
    "transported_effect",
]

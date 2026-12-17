"""Convert any certificate-bearing result into the unified :class:`Certificate`.

Each result type that carries a verdict implements :class:`SupportsCertificate` -- a
``to_certificate()`` method next to its own fields -- so this module needs to know none of them and
the dependency runs one way, from each domain module to :mod:`causalrl.certify.certificate`.
"""

from __future__ import annotations

from causalrl.certify.certificate import Certificate, SupportsCertificate

__all__ = ["as_certificate"]


def as_certificate(obj: object) -> Certificate:
    """Convert a result to a unified :class:`Certificate`.

    Accepts a ``Certificate`` (returned unchanged) or anything implementing
    :class:`~causalrl.certify.certificate.SupportsCertificate`: ``DecisionCertificate``,
    ``PivotalityCertificate``, ``TransportRegretCertificate``, ``BoundedSCMFit`` and
    ``ShiftReport``. Raises :class:`TypeError` for anything else.
    """
    if isinstance(obj, Certificate):
        return obj
    if isinstance(obj, SupportsCertificate):
        return obj.to_certificate()
    raise TypeError(f"cannot adapt {type(obj).__name__} to a Certificate")

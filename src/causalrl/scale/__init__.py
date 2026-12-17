"""Deprecated: the d3rlpy bridge moved to :mod:`causalrl.interop.d3rlpy` in 3.1.0 (removed in 4.0).

``certify_policy`` lives in :mod:`causalrl.ope.certify` (and at the top level); every third-party
adapter now lives under :mod:`causalrl.interop`. The ``causalrl[scale]`` install extra is unchanged.
"""

from __future__ import annotations

from causalrl._deprecation import warn_moved_package
from causalrl.ope.certify import certify_policy

__all__ = ["certify_policy"]

warn_moved_package(__name__, "causalrl.interop.d3rlpy (and causalrl.certify_policy)")

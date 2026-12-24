"""The one gate between user data and a routine that counts discrete cells.

Discovery, the tabular identification estimators and the discrete transport estimators all key their
counts on integers. Casting a column to ``int`` on the way in is silent for a continuous one: a
confounder on ``[0, 0.45]`` becomes a constant, every test involving it reports independence, and
the answer comes back confident and wrong. :func:`integer_codes` refuses instead.
"""

from __future__ import annotations

import numpy as np

from causalrl._typing import IntArray

__all__ = ["integer_codes"]


def integer_codes(column: object, name: str, *, hint: str = "") -> IntArray:
    """``column`` as a flat ``int64`` array, raising ``ValueError`` if that would change a value.

    Integer and boolean columns pass through; a float column passes when every value is exactly
    integral (``0.0 / 1.0`` labels are common), and is otherwise refused with the offending value.
    Nothing is rounded: ``2.9999999`` is refused too, because only the caller knows whether it is a
    label with float noise or a measurement. ``hint`` is appended to the message.
    """
    values = np.asarray(column).ravel()
    if values.dtype.kind in "iub":
        return values.astype(np.int64)
    numeric = values.astype(np.float64)
    bad = ~(np.isfinite(numeric) & (numeric == np.rint(numeric)))
    if bool(bad.any()):
        example = float(numeric[int(np.argmax(bad))])
        raise ValueError(
            f"column {name!r} is not integer-coded ({int(bad.sum())} of {numeric.size} values, "
            f"e.g. {example!r}). This routine counts discrete cells, and casting would silently "
            "merge different values. Encode the levels as integers or bin the column first "
            "(e.g. np.digitize)." + (f" {hint}" if hint else "")
        )
    return numeric.astype(np.int64)

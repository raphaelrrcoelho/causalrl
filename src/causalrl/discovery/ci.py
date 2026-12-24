"""Conditional-independence testing for discrete data: empirical conditional mutual information.

Numpy only (the project carries no SciPy dependency). Every constraint-based routine in
:mod:`causalrl.discovery` bottoms out here."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from causalrl._codes import integer_codes


def conditional_mutual_information(
    data: Mapping[str, np.ndarray], x: str, y: str, z: Sequence[str]
) -> float:
    """Empirical ``I(X; Y | Z)`` in nats (discrete columns; ``0`` iff ``X ⊥ Y | Z``).

    Counted with :func:`numpy.unique` over integer-encoded cells rather than a Python loop over
    rows. This is the inner loop of every discovery routine here -- PC, FCI and the interventional
    and invariance variants all bottom out in it, once per (pair, conditioning set) triple -- so its
    constant factor sets how large a problem ``discover`` can take at all. The counts are sparse
    (only cells that occur are materialised), so the memory cost follows the data rather than the
    product of the variables' level counts.

    Raises ``ValueError`` on a column that is not integer-coded; it is never truncated.
    """
    xs = integer_codes(data[x], x)
    ys = integer_codes(data[y], y)
    n = int(xs.size)
    if n == 0:
        return 0.0
    _, xcode = np.unique(xs, return_inverse=True)
    _, ycode = np.unique(ys, return_inverse=True)
    # Mix the conditioning columns into one integer key, then re-factorise it. A row-wise
    # np.unique(axis=0) would do the same job but sorts a structured view of the whole block,
    # which costs several times more than sorting the int64 keys it produces.
    zcode = np.zeros(n, dtype=np.int64)
    for name in z:
        _, column = np.unique(integer_codes(data[name], name), return_inverse=True)
        column = column.astype(np.int64).ravel()
        zcode = zcode * (int(column.max()) + 1) + column
    if z:
        _, zcode = np.unique(zcode, return_inverse=True)
        zcode = zcode.astype(np.int64).ravel()
    n_x = int(xcode.max()) + 1
    n_y = int(ycode.max()) + 1

    # One integer key per cell, so every count is a single sorted pass.
    xz_key = zcode * n_x + xcode
    yz_key = zcode * n_y + ycode
    joint_key = xz_key * n_y + ycode

    n_z = int(zcode.max()) + 1
    dense = n_z * n_x * n_y
    if dense <= max(4 * n, 1024):
        # Dense counting is a linear pass instead of a sort, and at this size the table is smaller
        # than the data. Above it, the sparse path keeps memory proportional to occupied cells.
        table = np.bincount(joint_key, minlength=dense)
        keys = np.flatnonzero(table)
        joint = table[keys]
        count_xz_dense = np.bincount(xz_key, minlength=n_z * n_x)
        count_yz_dense = np.bincount(yz_key, minlength=n_z * n_y)
        count_z_dense = np.bincount(zcode, minlength=n_z)
        cell_y = keys % n_y
        cell_rest = keys // n_y
        cell_x = cell_rest % n_x
        cell_z = cell_rest // n_x
        c_xz = count_xz_dense[cell_z * n_x + cell_x]
        c_yz = count_yz_dense[cell_z * n_y + cell_y]
        c_z = count_z_dense[cell_z]
    else:
        keys, joint = np.unique(joint_key, return_counts=True)
        uniq_xz, count_xz = np.unique(xz_key, return_counts=True)
        uniq_yz, count_yz = np.unique(yz_key, return_counts=True)
        uniq_z, count_z = np.unique(zcode, return_counts=True)
        cell_y = keys % n_y
        cell_rest = keys // n_y
        cell_x = cell_rest % n_x
        cell_z = cell_rest // n_x
        c_xz = count_xz[np.searchsorted(uniq_xz, cell_z * n_x + cell_x)]
        c_yz = count_yz[np.searchsorted(uniq_yz, cell_z * n_y + cell_y)]
        c_z = count_z[np.searchsorted(uniq_z, cell_z)]

    ratio = (joint * c_z) / (c_xz * c_yz)
    cmi = float(np.sum((joint / n) * np.log(ratio)))
    return max(cmi, 0.0)


def independent(
    data: Mapping[str, np.ndarray], x: str, y: str, z: Sequence[str], *, threshold: float
) -> bool:
    return conditional_mutual_information(data, x, y, z) < threshold

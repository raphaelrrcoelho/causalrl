"""Module-path deprecation: keep an old import path working while it points at the new home.

When a module moves, the old path becomes a two-line shim that calls :func:`alias_module`. The shim
replaces itself in :data:`sys.modules` with the *new* module object, so ``old is new`` holds and
everything -- private helpers a test reaches for, ``monkeypatch.setattr`` targets, ``isinstance``
on classes -- behaves exactly as before. Only the import emits a :class:`DeprecationWarning`.

The warning is attributed to the first frame outside the import machinery (the importer's own
line), not to ``<frozen importlib._bootstrap>``. That matters beyond tidiness: Python's default
filter shows a DeprecationWarning only when it is attributed to ``__main__``, so a warning pinned on
an importlib frame would be invisible to the script that actually needs to change.
"""

from __future__ import annotations

import importlib
import sys
import warnings

__all__ = ["alias_module"]


def _importer_stacklevel() -> int:
    # ``warnings.warn`` already skips importlib's bootstrap frames when it walks ``stacklevel``
    # frames up, so they are not counted here either; every other frame is.
    frame = sys._getframe(1)  # pyright: ignore[reportPrivateUsage]
    level = 1
    while frame is not None:
        name = frame.f_code.co_filename
        if "importlib" in name and "_bootstrap" in name:
            frame = frame.f_back
            continue
        machinery = name == __file__ or frame.f_globals.get("__name__") in _SHIMS
        # ``importlib.import_module`` is a real frame (counted) but not the importer either.
        machinery = machinery or frame.f_globals.get("__name__") == "importlib"
        if not machinery:
            return level
        frame = frame.f_back
        level += 1
    return 2


_SHIMS: set[str] = set()


def alias_module(old: str, new: str, *, removed_in: str = "4.0") -> None:
    """Make the module ``old`` an alias of ``new`` and warn that ``old`` is deprecated.

    Call it as the only statement of the shim left at the old path::

        from causalrl._deprecation import alias_module
        alias_module(__name__, "causalrl.transport.formula")
    """
    _SHIMS.add(old)
    target = importlib.import_module(new)
    warnings.warn(
        f"{old} moved to {new} in causalrl 3.1; the old path is removed in {removed_in}. "
        f"Import from {new} (or the top-level causalrl namespace) instead.",
        DeprecationWarning,
        stacklevel=_importer_stacklevel(),
    )
    sys.modules[old] = target

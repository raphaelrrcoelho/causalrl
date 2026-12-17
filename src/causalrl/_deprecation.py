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
from collections.abc import Callable, Mapping

__all__ = ["alias_module", "moved_attributes", "warn_moved_package"]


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


def moved_attributes(
    old: str, moved: Mapping[str, str], *, removed_in: str = "4.0"
) -> Callable[[str], object]:
    """A module ``__getattr__`` that resolves names moved out of ``old``, with a warning.

    For a module that was *split*, so the whole module cannot be aliased: assign the result as the
    old module's ``__getattr__``, mapping each moved name to its new module::

        __getattr__ = moved_attributes(__name__, {"Domain": "causalrl.transport.identify"})
    """

    def __getattr__(name: str) -> object:
        new = moved.get(name)
        if new is None:
            raise AttributeError(f"module {old!r} has no attribute {name!r}")
        warnings.warn(
            f"{old}.{name} moved to {new} in causalrl 3.1; the old path is removed in "
            f"{removed_in}. Import it from {new} (or the top-level causalrl namespace) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(importlib.import_module(new), name)

    return __getattr__


def warn_moved_package(old: str, new: str, *, removed_in: str = "4.0") -> None:
    """Warn that the package ``old`` is deprecated, attributing the warning to its importer.

    For a package that cannot be aliased with :func:`alias_module` because its own submodules are
    still imported through it (each of those is a shim of its own). Call it from the package's
    ``__init__``.
    """
    _SHIMS.add(old)
    warnings.warn(
        f"{old} is deprecated and is removed in {removed_in}; use {new} instead.",
        DeprecationWarning,
        stacklevel=_importer_stacklevel(),
    )

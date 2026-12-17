"""Lazy subpackage namespaces: ``from causalrl.agents import DOVI`` without importing every agent.

A subpackage ``__init__`` declares the names it re-exports in a generated ``_EXPORTS`` table
(``tools/sync_exports.py`` derives it from the top-level ``_API`` table: a subpackage re-exports
exactly the public names whose home module lives under it) and binds the two hooks this module
builds. A name's module is imported on first access and the value cached in the package, so
``import causalrl.agents`` stays cheap and torch-free.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from importlib import import_module

__all__ = ["lazy_namespace"]


def lazy_namespace(
    package: str, exports: Mapping[str, tuple[str, str]]
) -> tuple[Callable[[str], object], Callable[[], list[str]]]:
    """``(__getattr__, __dir__)`` for ``package``, resolving ``exports``: name -> (module, attr)."""

    def __getattr__(name: str) -> object:
        target = exports.get(name)
        if target is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        module, attribute = target
        value = getattr(import_module(module), attribute)
        setattr(sys.modules[package], name, value)  # cache: later lookups skip __getattr__
        return value

    def __dir__() -> list[str]:
        return sorted(set(vars(sys.modules[package])) | set(exports))

    return __getattr__, __dir__

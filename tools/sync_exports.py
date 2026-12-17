#!/usr/bin/env python3
"""Regenerate the export blocks derived from the ``_API`` table of ``src/causalrl/__init__.py``.

The package loads its public names lazily through ``__getattr__``, which type checkers and editors
cannot see through: without the block, ``from causalrl import CausalGraph`` is typed ``object``.
The block re-imports every name of the ``_API`` and ``_DEPRECATED`` tables eagerly, for type
checkers only, using the ``from module import name as name`` form that marks a re-export in a
``py.typed`` package.

It also writes the lazy namespace of each subpackage in :data:`SUBPACKAGES`: the subpackage
re-exports exactly the public names whose home module lives under it, through an ``_EXPORTS``
table, a literal ``__all__`` and the same kind of type-checking block.

Run it after adding, removing or moving an export::

    python tools/sync_exports.py

``tests/test_public_api.py`` fails when a block and the table disagree.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INIT = ROOT / "src" / "causalrl" / "__init__.py"
BEGIN = "    # BEGIN GENERATED EXPORT IMPORTS (tools/sync_exports.py)"
END = "    # END GENERATED EXPORT IMPORTS"

SUBPACKAGES = ("agents", "data", "envs", "eval", "identification", "interop")
SUB_BEGIN = "# BEGIN GENERATED NAMESPACE (tools/sync_exports.py)"
SUB_END = "# END GENERATED NAMESPACE"


def read_exports(source: str) -> dict[str, tuple[str, str]]:
    """The ``name -> (module, attribute)`` map declared by the ``_API`` table of ``source``."""
    # Parse with the generated block blanked, so an empty or half-written block cannot stop a
    # regeneration.
    start, stop = source.index(BEGIN), source.index(END) + len(END)
    for node in ast.parse(source[:start] + "    pass" + source[stop:]).body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_API"
            and node.value is not None
        ):
            table: dict[str, dict[str, str]] = ast.literal_eval(node.value)
            out: dict[str, tuple[str, str]] = {}
            for names in table.values():
                for name, target in names.items():
                    module, _, attribute = target.partition(":")
                    out[name] = (module, attribute or name)
            return out
    raise SystemExit("no _API table found in " + str(INIT))


def read_deprecated(source: str) -> dict[str, tuple[str, str]]:
    """The ``name -> (module, attribute)`` map of the deprecated top-level names."""
    start, stop = source.index(BEGIN), source.index(END) + len(END)
    for node in ast.parse(source[:start] + "    pass" + source[stop:]).body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_DEPRECATED"
            and node.value is not None
        ):
            table: dict[str, str] = ast.literal_eval(node.value)
            return {
                name: (target.partition(":")[0], target.partition(":")[2] or name)
                for name, target in table.items()
            }
    return {}


def render(exports: dict[str, tuple[str, str]]) -> str:
    # One import per line (the isort default for ``as`` imports, so ruff leaves it alone). An export
    # under a different name is not a redundant alias, so ruff cannot tell it is re-exported
    # through the dynamic ``__all__``; it carries a ``noqa``.
    lines = [BEGIN]
    for name, (module, attribute) in sorted(exports.items(), key=lambda kv: (kv[1], kv[0])):
        noqa = "" if attribute == name else "  # noqa: F401  # pyright: ignore[reportUnusedImport]"
        lines.append(f"    from {module} import {attribute} as {name}{noqa}")
    lines.append(END)
    return "\n".join(lines)


def subpackage_exports(
    exports: dict[str, tuple[str, str]], package: str
) -> dict[str, tuple[str, str]]:
    """The slice of ``exports`` whose home module lives under ``causalrl.<package>``."""
    prefix = f"causalrl.{package}."
    return {name: target for name, target in exports.items() if target[0].startswith(prefix)}


def render_namespace(exports: dict[str, tuple[str, str]]) -> str:
    """A subpackage ``__init__``'s generated region: table, ``__all__``, type-checking block."""
    ordered = sorted(exports.items(), key=lambda kv: (kv[1], kv[0]))
    lines = [SUB_BEGIN, "_EXPORTS: dict[str, tuple[str, str]] = {"]
    lines += [f'    "{name}": ("{module}", "{attr}"),' for name, (module, attr) in ordered]
    lines += ["}", "", "__all__ = ["]
    lines += [f'    "{name}",' for name in sorted(exports)]
    lines += ["]", "", "if _TYPE_CHECKING:"]
    for name, (module, attribute) in ordered:
        noqa = "" if attribute == name else "  # noqa: F401  # pyright: ignore[reportUnusedImport]"
        lines.append(f"    from {module} import {attribute} as {name}{noqa}")
    lines.append(SUB_END)
    return "\n".join(lines)


def main() -> int:
    source = INIT.read_text(encoding="utf-8")
    start = source.index(BEGIN)
    stop = source.index(END) + len(END)
    exports = read_exports(source)
    block = render({**exports, **read_deprecated(source)})
    INIT.write_text(source[:start] + block + source[stop:], "utf-8")
    written = [INIT]
    for package in SUBPACKAGES:
        path = INIT.parent / package / "__init__.py"
        text = path.read_text(encoding="utf-8")
        start, stop = text.index(SUB_BEGIN), text.index(SUB_END) + len(SUB_END)
        region = render_namespace(subpackage_exports(exports, package))
        path.write_text(text[:start] + region + text[stop:], "utf-8")
        written.append(path)
    ruff = [sys.executable, "-m", "ruff"]
    paths = [str(p) for p in written]
    subprocess.run([*ruff, "check", "--fix", "--select", "I,RUF022", "--quiet", *paths], check=True)
    subprocess.run([*ruff, "format", "--quiet", *paths], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

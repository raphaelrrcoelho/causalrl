"""The 3.1 module moves: every old path still imports, warns once, and *is* the new module."""

from __future__ import annotations

import importlib
import subprocess
import sys
import warnings

import pytest

MOVES = {
    "causalrl.identification.transport": "causalrl.transport.formula",
    "causalrl.identification.transport_regret": "causalrl.transport.regret",
    "causalrl.identification.bounds": "causalrl.bounds.partial",
    "causalrl.scm.graph": "causalrl.graphs.causal_graph",
}


@pytest.mark.parametrize(("old", "new"), sorted(MOVES.items()))
def test_old_path_is_the_new_module_and_warns(old: str, new: str) -> None:
    # A fresh interpreter: the shim warns at import, and this process has imported it already.
    code = (
        "import warnings, importlib\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        f"    old = importlib.import_module({old!r})\n"
        f"new = importlib.import_module({new!r})\n"
        "assert old is new, (old, new)\n"
        "msgs = [str(x.message) for x in w if issubclass(x.category, DeprecationWarning)]\n"
        f"assert any({new!r} in m for m in msgs), msgs\n"
        # Attributed to this script, not to an importlib frame, so default filters show it.
        "assert all(x.filename == '<string>' for x in w if 'moved to' in str(x.message)), "
        "[x.filename for x in w]\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_from_import_of_a_name_through_the_old_path_still_works() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from causalrl.identification.bounds import manski_bounds
        from causalrl.scm.graph import CausalGraph
    from causalrl import CausalGraph as Canonical
    from causalrl.bounds import manski_bounds as canonical_manski

    assert CausalGraph is Canonical
    assert manski_bounds is canonical_manski


def test_importing_the_library_surface_touches_no_deprecated_path() -> None:
    # The library itself must not import its own shims, or every user would see the warning.
    code = (
        "import warnings\n"
        "warnings.simplefilter('error', DeprecationWarning)\n"
        "import causalrl\n"
        "for name in causalrl.__all__:\n"
        "    try:\n"
        "        getattr(causalrl, name)\n"
        "    except ImportError:\n"
        "        pass  # an optional extra not installed here\n"
        "import causalrl.discovery, causalrl.transport, causalrl.bounds, causalrl.graphs\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_discovery_package_keeps_its_public_surface() -> None:
    discovery = importlib.import_module("causalrl.discovery")
    for name in (
        "CPDAG",
        "PAG",
        "conditional_mutual_information",
        "discover",
        "discover_interventional",
        "discover_latent",
        "orient",
    ):
        assert hasattr(discovery, name), name

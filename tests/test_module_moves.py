"""The 3.1 module moves: every old path still imports, warns once, and *is* the new module."""

from __future__ import annotations

import importlib
import subprocess
import sys
import warnings

import pytest

MOVES = {
    "causalrl.agents.cgfa_critic": "causalrl.agents.cgfa.critic",
    "causalrl.agents.factored_advantage": "causalrl.agents.cgfa.advantage",
    "causalrl.scale.d3rlpy": "causalrl.interop.d3rlpy",
    "causalrl.agents.primitives": "causalrl.ope.bounds",
    "causalrl.identification.estimate": "causalrl.bounds.decision",
    "causalrl.identification.decision": "causalrl.bounds.decision",
    "causalrl.identification.counterfactual_bounds": "causalrl.bounds.counterfactual",
    "causalrl.interop.columnar_sim": "causalrl.envs.columnar",
    "causalrl.protocols": "causalrl.envs.protocols",
    "causalrl.agents.no_regret": "causalrl.magames.no_regret",
    "causalrl.games": "causalrl.magames.game",
    "causalrl.backends.streaming": "causalrl.data.streaming",
    "causalrl.ope.sequential_test": "causalrl.ope.confidence_sequence",
    "causalrl.ope.sequential": "causalrl.ope.longitudinal",
    "causalrl.identification.transport": "causalrl.transport.formula",
    "causalrl.identification.transport_regret": "causalrl.transport.regret",
    "causalrl.identification.bounds": "causalrl.bounds.partial",
    "causalrl.scm.graph": "causalrl.graphs.causal_graph",
}

# Names moved out of a module that was split: (old module, name) -> new module. The old module
# stays importable without a warning (it still has a home for its other names, or is a stub) and
# warns when the moved name is read through it.
SPLIT = {
    ("causalrl.identification.id_algorithm", "Domain"): "causalrl.transport.identify",
    ("causalrl.identification.id_algorithm", "identify_transport"): "causalrl.transport.identify",
    ("causalrl.identification.id_algorithm", "estimate_effect"): "causalrl.estimate.discrete",
    (
        "causalrl.identification.id_algorithm",
        "estimate_transported_effect",
    ): "causalrl.transport.estimate",
    ("causalrl.imitation", "is_imitable"): "causalrl.identification.imitation",
    ("causalrl.imitation", "CausalImitator"): "causalrl.agents.imitation",
    ("causalrl.agents.mbrl", "BackdoorAdjustedAgent"): "causalrl.agents.backdoor",
    ("causalrl.agents.mbrl", "CertifiedPolicyAgent"): "causalrl.agents.certified",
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


@pytest.mark.parametrize(("where", "new"), sorted(SPLIT.items()))
def test_a_name_split_out_of_a_module_still_resolves_and_warns(
    where: tuple[str, str], new: str
) -> None:
    old, name = where
    module = importlib.import_module(old)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = getattr(module, name)
    assert value is getattr(importlib.import_module(new), name)
    messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any(new in m for m in messages), messages


def test_the_scale_package_warns_and_still_reexports_certify_policy() -> None:
    code = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        "    from causalrl.scale import certify_policy\n"
        "from causalrl import certify_policy as canonical\n"
        "assert certify_policy is canonical\n"
        "assert any('causalrl.interop.d3rlpy' in str(x.message) for x in w), w\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_shaping_still_reexports_the_tabular_mdp() -> None:
    from causalrl.envs.tabular import TabularMDP, q_learning, value_iteration
    from causalrl.shaping import TabularMDP as Old
    from causalrl.shaping import q_learning as old_q
    from causalrl.shaping import value_iteration as old_vi

    assert (Old, old_q, old_vi) == (TabularMDP, q_learning, value_iteration)

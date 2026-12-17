"""Environments: the :class:`CausalEnv` protocol and wrapper, the confounded suite, and the tabular
MDP the shaping and curriculum tasks use.

Every public name whose home module lives here is re-exported, lazily: a name's module is imported
on first access, so importing this package costs nothing (and, for the torch-backed modules, does
not import PyTorch). ``causalrl`` itself is the canonical import; this is the second spelling a
caller reasonably reaches for. The list is generated from the top-level table by
``tools/sync_exports.py``.
"""

from typing import TYPE_CHECKING as _TYPE_CHECKING

from causalrl._lazy import lazy_namespace

# BEGIN GENERATED NAMESPACE (tools/sync_exports.py)
_EXPORTS: dict[str, tuple[str, str]] = {
    "CausalEnv": ("causalrl.envs.base", "CausalEnv"),
    "ConfoundedMDP": ("causalrl.envs.base", "ConfoundedMDP"),
    "ColumnarSimulator": ("causalrl.envs.columnar", "ColumnarSimulator"),
    "check_conformance": ("causalrl.envs.columnar", "check_conformance"),
    "simulator_from_callables": ("causalrl.envs.columnar", "simulator_from_callables"),
    "CausalEnvProtocol": ("causalrl.envs.protocols", "CausalEnvProtocol"),
    "DictNoiseLedger": ("causalrl.envs.protocols", "DictNoiseLedger"),
    "NoiseLedger": ("causalrl.envs.protocols", "NoiseLedger"),
    "NoisePosterior": ("causalrl.envs.protocols", "NoisePosterior"),
    "SCMCausalEnv": ("causalrl.envs.protocols", "SCMCausalEnv"),
    "register_envs": ("causalrl.envs.registration", "register_envs"),
    "ConfoundedContextualBandit": (
        "causalrl.envs.suite.confounded_context",
        "ConfoundedContextualBandit",
    ),
    "ContinuousConfoundedBandit": (
        "causalrl.envs.suite.continuous_confounded",
        "ContinuousConfoundedBandit",
    ),
    "CounterfactualBanditEnv": (
        "causalrl.envs.suite.counterfactual_bandit",
        "CounterfactualBanditEnv",
    ),
    "DTREnv": ("causalrl.envs.suite.dtr", "DTREnv"),
    "DistractorReachEnv": ("causalrl.envs.suite.factored", "DistractorReachEnv"),
    "ConfoundedGridworld": ("causalrl.envs.suite.gridworld", "ConfoundedGridworld"),
    "MABUCEnv": ("causalrl.envs.suite.mabuc", "MABUCEnv"),
    "StructuralCausalBanditEnv": ("causalrl.envs.suite.scbandit", "StructuralCausalBanditEnv"),
    "SequentialDTREnv": ("causalrl.envs.suite.seq_dtr", "SequentialDTREnv"),
    "SequentialMABUCEnv": ("causalrl.envs.suite.seq_mabuc", "SequentialMABUCEnv"),
    "SimpsonBandit": ("causalrl.envs.suite.simpson_bandit", "SimpsonBandit"),
    "TransportableConfoundedBandit": (
        "causalrl.envs.suite.transport_bandit",
        "TransportableConfoundedBandit",
    ),
    "TabularMDP": ("causalrl.envs.tabular", "TabularMDP"),
    "q_learning": ("causalrl.envs.tabular", "q_learning"),
    "value_iteration": ("causalrl.envs.tabular", "value_iteration"),
    "CausalEnvWrapper": ("causalrl.envs.wrapper", "CausalEnvWrapper"),
}

__all__ = [
    "CausalEnv",
    "CausalEnvProtocol",
    "CausalEnvWrapper",
    "ColumnarSimulator",
    "ConfoundedContextualBandit",
    "ConfoundedGridworld",
    "ConfoundedMDP",
    "ContinuousConfoundedBandit",
    "CounterfactualBanditEnv",
    "DTREnv",
    "DictNoiseLedger",
    "DistractorReachEnv",
    "MABUCEnv",
    "NoiseLedger",
    "NoisePosterior",
    "SCMCausalEnv",
    "SequentialDTREnv",
    "SequentialMABUCEnv",
    "SimpsonBandit",
    "StructuralCausalBanditEnv",
    "TabularMDP",
    "TransportableConfoundedBandit",
    "check_conformance",
    "q_learning",
    "register_envs",
    "simulator_from_callables",
    "value_iteration",
]

if _TYPE_CHECKING:
    from causalrl.envs.base import CausalEnv as CausalEnv
    from causalrl.envs.base import ConfoundedMDP as ConfoundedMDP
    from causalrl.envs.columnar import ColumnarSimulator as ColumnarSimulator
    from causalrl.envs.columnar import check_conformance as check_conformance
    from causalrl.envs.columnar import simulator_from_callables as simulator_from_callables
    from causalrl.envs.protocols import CausalEnvProtocol as CausalEnvProtocol
    from causalrl.envs.protocols import DictNoiseLedger as DictNoiseLedger
    from causalrl.envs.protocols import NoiseLedger as NoiseLedger
    from causalrl.envs.protocols import NoisePosterior as NoisePosterior
    from causalrl.envs.protocols import SCMCausalEnv as SCMCausalEnv
    from causalrl.envs.registration import register_envs as register_envs
    from causalrl.envs.suite.confounded_context import (
        ConfoundedContextualBandit as ConfoundedContextualBandit,
    )
    from causalrl.envs.suite.continuous_confounded import (
        ContinuousConfoundedBandit as ContinuousConfoundedBandit,
    )
    from causalrl.envs.suite.counterfactual_bandit import (
        CounterfactualBanditEnv as CounterfactualBanditEnv,
    )
    from causalrl.envs.suite.dtr import DTREnv as DTREnv
    from causalrl.envs.suite.factored import DistractorReachEnv as DistractorReachEnv
    from causalrl.envs.suite.gridworld import ConfoundedGridworld as ConfoundedGridworld
    from causalrl.envs.suite.mabuc import MABUCEnv as MABUCEnv
    from causalrl.envs.suite.scbandit import StructuralCausalBanditEnv as StructuralCausalBanditEnv
    from causalrl.envs.suite.seq_dtr import SequentialDTREnv as SequentialDTREnv
    from causalrl.envs.suite.seq_mabuc import SequentialMABUCEnv as SequentialMABUCEnv
    from causalrl.envs.suite.simpson_bandit import SimpsonBandit as SimpsonBandit
    from causalrl.envs.suite.transport_bandit import (
        TransportableConfoundedBandit as TransportableConfoundedBandit,
    )
    from causalrl.envs.tabular import TabularMDP as TabularMDP
    from causalrl.envs.tabular import q_learning as q_learning
    from causalrl.envs.tabular import value_iteration as value_iteration
    from causalrl.envs.wrapper import CausalEnvWrapper as CausalEnvWrapper
# END GENERATED NAMESPACE

__getattr__, __dir__ = lazy_namespace(__name__, _EXPORTS)

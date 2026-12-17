"""Causal RL agents: bandits, deconfounded planners, fitted-Q, imitation, and the CGFA blocks.

:mod:`.backdoor` holds the deconfounding planners and :mod:`.certified` the certify-or-abstain
agent; :class:`~causalrl.agents.causal_mbrl.CausalMBRLAgent` routes a problem to the right one.
:mod:`.cgfa` holds the graph-factored advantage building blocks for an existing PPO loop.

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
    "Anytime": ("causalrl.agents.anytime", "Anytime"),
    "AnytimeInterventionSearch": ("causalrl.agents.anytime", "AnytimeInterventionSearch"),
    "SearchReport": ("causalrl.agents.anytime", "SearchReport"),
    "BackdoorAdjustedAgent": ("causalrl.agents.backdoor", "BackdoorAdjustedAgent"),
    "DiscoveryBackdoorAgent": ("causalrl.agents.backdoor", "DiscoveryBackdoorAgent"),
    "FunctionApproxBackdoorAgent": ("causalrl.agents.backdoor", "FunctionApproxBackdoorAgent"),
    "GFormulaBackdoorAgent": ("causalrl.agents.backdoor", "GFormulaBackdoorAgent"),
    "TransportBackdoorAgent": ("causalrl.agents.backdoor", "TransportBackdoorAgent"),
    "CausalThompsonSampling": ("causalrl.agents.bandits", "CausalThompsonSampling"),
    "NaiveThompsonSampling": ("causalrl.agents.bandits", "NaiveThompsonSampling"),
    "Agent": ("causalrl.agents.base", "Agent"),
    "NaiveOffline": ("causalrl.agents.baselines", "NaiveOffline"),
    "OnlineOnlyUCB": ("causalrl.agents.baselines", "OnlineOnlyUCB"),
    "BoundedFittedQIteration": ("causalrl.agents.bounded_fitted", "BoundedFittedQIteration"),
    "CausalMBRLAgent": ("causalrl.agents.causal_mbrl", "CausalMBRLAgent"),
    "CertifiedPolicyAgent": ("causalrl.agents.certified", "CertifiedPolicyAgent"),
    "FactoredAdvantageConfig": ("causalrl.agents.cgfa.advantage", "FactoredAdvantageConfig"),
    "blend_advantages": ("causalrl.agents.cgfa.advantage", "blend_advantages"),
    "factor_gae": ("causalrl.agents.cgfa.advantage", "factor_gae"),
    "factor_rewards": ("causalrl.agents.cgfa.advantage", "factor_rewards"),
    "factored_advantage": ("causalrl.agents.cgfa.advantage", "factored_advantage"),
    "CGFAAdvantages": ("causalrl.agents.cgfa.critic", "CGFAAdvantages"),
    "CGFACriticConfig": ("causalrl.agents.cgfa.critic", "CGFACriticConfig"),
    "CGFALosses": ("causalrl.agents.cgfa.critic", "CGFALosses"),
    "CGFAUpdateStats": ("causalrl.agents.cgfa.critic", "CGFAUpdateStats"),
    "FactoredCritic": ("causalrl.agents.cgfa.critic", "FactoredCritic"),
    "CounterfactualOptimalPolicy": (
        "causalrl.agents.counterfactual",
        "CounterfactualOptimalPolicy",
    ),
    "DeepDeconfoundedQ": ("causalrl.agents.deep_deconfounded", "DeepDeconfoundedQ"),
    "DOVI": ("causalrl.agents.dovi", "DOVI"),
    "FittedQIteration": ("causalrl.agents.fitted", "FittedQIteration"),
    "BehavioralCloning": ("causalrl.agents.imitation", "BehavioralCloning"),
    "CausalImitator": ("causalrl.agents.imitation", "CausalImitator"),
    "InterventionalAgent": ("causalrl.agents.interventional", "InterventionalAgent"),
    "ScalarAgentAdapter": ("causalrl.agents.interventional", "ScalarAgentAdapter"),
    "UCDTR": ("causalrl.agents.offline_online", "UCDTR"),
    "OnlineCausalMBRL": ("causalrl.agents.online_causal_mbrl", "OnlineCausalMBRL"),
    "BruteForceInterventionTS": ("causalrl.agents.scbandit", "BruteForceInterventionTS"),
    "FixedSetThompsonSampling": ("causalrl.agents.scbandit", "FixedSetThompsonSampling"),
    "NaivePOMISThompsonSampling": ("causalrl.agents.scbandit", "NaivePOMISThompsonSampling"),
    "POMISThompsonSampling": ("causalrl.agents.scbandit", "POMISThompsonSampling"),
}

__all__ = [
    "DOVI",
    "UCDTR",
    "Agent",
    "Anytime",
    "AnytimeInterventionSearch",
    "BackdoorAdjustedAgent",
    "BehavioralCloning",
    "BoundedFittedQIteration",
    "BruteForceInterventionTS",
    "CGFAAdvantages",
    "CGFACriticConfig",
    "CGFALosses",
    "CGFAUpdateStats",
    "CausalImitator",
    "CausalMBRLAgent",
    "CausalThompsonSampling",
    "CertifiedPolicyAgent",
    "CounterfactualOptimalPolicy",
    "DeepDeconfoundedQ",
    "DiscoveryBackdoorAgent",
    "FactoredAdvantageConfig",
    "FactoredCritic",
    "FittedQIteration",
    "FixedSetThompsonSampling",
    "FunctionApproxBackdoorAgent",
    "GFormulaBackdoorAgent",
    "InterventionalAgent",
    "NaiveOffline",
    "NaivePOMISThompsonSampling",
    "NaiveThompsonSampling",
    "OnlineCausalMBRL",
    "OnlineOnlyUCB",
    "POMISThompsonSampling",
    "ScalarAgentAdapter",
    "SearchReport",
    "TransportBackdoorAgent",
    "blend_advantages",
    "factor_gae",
    "factor_rewards",
    "factored_advantage",
]

if _TYPE_CHECKING:
    from causalrl.agents.anytime import Anytime as Anytime
    from causalrl.agents.anytime import AnytimeInterventionSearch as AnytimeInterventionSearch
    from causalrl.agents.anytime import SearchReport as SearchReport
    from causalrl.agents.backdoor import BackdoorAdjustedAgent as BackdoorAdjustedAgent
    from causalrl.agents.backdoor import DiscoveryBackdoorAgent as DiscoveryBackdoorAgent
    from causalrl.agents.backdoor import FunctionApproxBackdoorAgent as FunctionApproxBackdoorAgent
    from causalrl.agents.backdoor import GFormulaBackdoorAgent as GFormulaBackdoorAgent
    from causalrl.agents.backdoor import TransportBackdoorAgent as TransportBackdoorAgent
    from causalrl.agents.bandits import CausalThompsonSampling as CausalThompsonSampling
    from causalrl.agents.bandits import NaiveThompsonSampling as NaiveThompsonSampling
    from causalrl.agents.base import Agent as Agent
    from causalrl.agents.baselines import NaiveOffline as NaiveOffline
    from causalrl.agents.baselines import OnlineOnlyUCB as OnlineOnlyUCB
    from causalrl.agents.bounded_fitted import BoundedFittedQIteration as BoundedFittedQIteration
    from causalrl.agents.causal_mbrl import CausalMBRLAgent as CausalMBRLAgent
    from causalrl.agents.certified import CertifiedPolicyAgent as CertifiedPolicyAgent
    from causalrl.agents.cgfa.advantage import FactoredAdvantageConfig as FactoredAdvantageConfig
    from causalrl.agents.cgfa.advantage import blend_advantages as blend_advantages
    from causalrl.agents.cgfa.advantage import factor_gae as factor_gae
    from causalrl.agents.cgfa.advantage import factor_rewards as factor_rewards
    from causalrl.agents.cgfa.advantage import factored_advantage as factored_advantage
    from causalrl.agents.cgfa.critic import CGFAAdvantages as CGFAAdvantages
    from causalrl.agents.cgfa.critic import CGFACriticConfig as CGFACriticConfig
    from causalrl.agents.cgfa.critic import CGFALosses as CGFALosses
    from causalrl.agents.cgfa.critic import CGFAUpdateStats as CGFAUpdateStats
    from causalrl.agents.cgfa.critic import FactoredCritic as FactoredCritic
    from causalrl.agents.counterfactual import (
        CounterfactualOptimalPolicy as CounterfactualOptimalPolicy,
    )
    from causalrl.agents.deep_deconfounded import DeepDeconfoundedQ as DeepDeconfoundedQ
    from causalrl.agents.dovi import DOVI as DOVI
    from causalrl.agents.fitted import FittedQIteration as FittedQIteration
    from causalrl.agents.imitation import BehavioralCloning as BehavioralCloning
    from causalrl.agents.imitation import CausalImitator as CausalImitator
    from causalrl.agents.interventional import InterventionalAgent as InterventionalAgent
    from causalrl.agents.interventional import ScalarAgentAdapter as ScalarAgentAdapter
    from causalrl.agents.offline_online import UCDTR as UCDTR
    from causalrl.agents.online_causal_mbrl import OnlineCausalMBRL as OnlineCausalMBRL
    from causalrl.agents.scbandit import BruteForceInterventionTS as BruteForceInterventionTS
    from causalrl.agents.scbandit import FixedSetThompsonSampling as FixedSetThompsonSampling
    from causalrl.agents.scbandit import NaivePOMISThompsonSampling as NaivePOMISThompsonSampling
    from causalrl.agents.scbandit import POMISThompsonSampling as POMISThompsonSampling
# END GENERATED NAMESPACE

__getattr__, __dir__ = lazy_namespace(__name__, _EXPORTS)

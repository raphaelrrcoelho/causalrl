"""Deconfounding planners: fit an interventional model by back-door adjustment, then act on it.

Every planner here fits an interventional outcome model and every ``act`` **reads that model at the
observation**: the tabular agents (:mod:`.tabular`) look the action values up in the observed
back-door stratum, the function-approximation agent evaluates ``qhat(a, z)`` at the observed
confounder, and the g-formula agent evaluates its per-action T-learner at the observed covariate
row (:mod:`.regression`). The marginal ``argmax_a E[Y | do(a)]`` is the answer only when the
observation supplies no context -- the arm that wins on average need not win in any particular
stratum, which is the whole point of a policy. :class:`~causalrl.agents.causal_mbrl.CausalMBRLAgent`
routes a problem to the right one.
"""

from causalrl.agents.backdoor.regression import FunctionApproxBackdoorAgent, GFormulaBackdoorAgent
from causalrl.agents.backdoor.tabular import (
    BackdoorAdjustedAgent,
    DiscoveryBackdoorAgent,
    TransportBackdoorAgent,
)

__all__ = [
    "BackdoorAdjustedAgent",
    "DiscoveryBackdoorAgent",
    "FunctionApproxBackdoorAgent",
    "GFormulaBackdoorAgent",
    "TransportBackdoorAgent",
]

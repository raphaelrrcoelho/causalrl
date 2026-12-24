"""Back-door agents over discrete strata: handed the graph, transported, or discovering it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from causalrl.agents._common import greedy_action
from causalrl.agents.backdoor._strata import (
    backdoor_value,
    stratum_action,
    stratum_action_values,
    transport_value,
)
from causalrl.agents.base import BatchAgent
from causalrl.discovery import discover
from causalrl.graphs.causal_graph import CausalGraph
from causalrl.identification.criteria import backdoor_adjustment_set
from causalrl.transport.identify import is_transportable_effect

__all__ = ["BackdoorAdjustedAgent", "DiscoveryBackdoorAgent", "TransportBackdoorAgent"]


class BackdoorAdjustedAgent(BatchAgent):
    """Active deconfounded optimizer: pick the action with the highest back-door-adjusted value
    ``E[Y | do(A=a)] = Σ_z P(z) · E[Y | A=a, Z=z]``, with the adjustment set read from the graph via
    :func:`~causalrl.backdoor_adjustment_set`.

    Unlike the certify-gated agent (whose ceiling is the behavior policy), this *recovers* the
    interventional optimum from confounded logs, given an observed admissible adjustment set. It is
    fitted on columnar data ``{treatment, outcome, *adjustment}`` (equal-length arrays).

    :meth:`fit` keeps the per-stratum conditional means, so :meth:`act` is a *policy* over the
    adjustment set — ``argmax_a Ehat[Y | do(a), Z=z]`` — not the one action that wins on average.
    """

    def __init__(
        self,
        n_actions: int,
        *,
        graph: CausalGraph,
        treatment: str = "A",
        outcome: str = "Y",
    ) -> None:
        self.n_actions = n_actions
        self.treatment = treatment
        self.outcome = outcome
        self.adjustment: tuple[str, ...] = tuple(
            sorted(backdoor_adjustment_set(graph, treatment, outcome))
        )
        self._best_action = 0
        self.values: list[float] = [0.0] * n_actions
        self._stratum_values: dict[tuple[Any, ...], tuple[float, ...]] = {}

    def fit(self, data: Mapping[str, np.ndarray]) -> BackdoorAdjustedAgent:
        """Estimate each action's back-door-adjusted value, cache the per-stratum action values
        :meth:`act` conditions on, and record the marginal argmax. Returns ``self``."""
        self.values = [self._adjusted_value(a, data) for a in range(self.n_actions)]
        self._best_action = greedy_action(self.values)
        self._stratum_values = stratum_action_values(
            data, self.treatment, self.outcome, self.adjustment, self.n_actions
        )
        return self

    def _adjusted_value(self, action: int, data: Mapping[str, np.ndarray]) -> float:
        return backdoor_value(action, data, self.treatment, self.outcome, self.adjustment)

    def act(self, observation: dict[str, Any]) -> int:
        """Contextual policy ``argmax_a Ehat[Y | do(A=a), Z=z]`` at the adjustment values in
        ``observation`` (supplied by name, e.g. ``{"Z": 1}``).

        Conditioning on the back-door set is what makes this a policy rather than a single action:
        the arm that wins *after* averaging over Z need not win *inside* a stratum. With none of
        the adjustment variables supplied — or an empty adjustment set, or a stratum never logged —
        the marginal decision ``argmax_a E[Y | do(a)]`` is returned, which is the right call when
        there is no context to condition on. A partial adjustment set raises.
        """
        return stratum_action(self._stratum_values, observation, self.adjustment, self._best_action)


class TransportBackdoorAgent(BatchAgent):
    """Deconfound + transport: back-door-adjust for the confounders (source weighting) and reweight
    the selection variables by the target distribution, then ship the argmax of the transported
    interventional value ``E_target[Y | do(A=a)]``. Extends :class:`BackdoorAdjustedAgent` to carry
    a policy across a covariate shift where a correlational agent cannot.

    The back-door set comes from ``graph`` via :func:`~causalrl.backdoor_adjustment_set` (minus the
    declared ``transport`` variables); the estimand's transportability is confirmed up front with
    :func:`~causalrl.is_transportable_effect` (dogfooding the identification layer). Fitted on
    columnar source logs plus unlabeled target draws of the transport variables via :meth:`fit`.

    :meth:`act` is a *policy* over ``adjustment + transport``: the transported marginal can say
    "never play arm 1" while arm 1 still wins in a particular cell.
    """

    def __init__(
        self,
        n_actions: int,
        *,
        graph: CausalGraph,
        treatment: str = "A",
        outcome: str = "Y",
        transport: Sequence[str] = ("W",),
    ) -> None:
        self.n_actions = n_actions
        self.treatment = treatment
        self.outcome = outcome
        self.transport = tuple(transport)
        adjust = set(backdoor_adjustment_set(graph, treatment, outcome)) - set(self.transport)
        self.adjustment: tuple[str, ...] = tuple(sorted(adjust))
        self.transportable = is_transportable_effect(
            graph, {treatment}, {outcome}, set(self.transport)
        )
        self._context: tuple[str, ...] = self.adjustment + self.transport
        self._best_action = 0
        self.values: list[float] = [0.0] * n_actions
        self._stratum_values: dict[tuple[Any, ...], tuple[float, ...]] = {}

    def fit(
        self,
        source: Mapping[str, np.ndarray],
        *,
        target_covariates: Mapping[str, np.ndarray],
    ) -> TransportBackdoorAgent:
        """Estimate each action's transported interventional value, cache the per-cell action
        values :meth:`act` conditions on, and record the marginal argmax. Returns ``self``.

        ``source`` is columnar ``{treatment, outcome, *adjustment, *transport}``;
        ``target_covariates`` supplies unlabeled target draws of the ``transport`` variables.
        """
        self._stratum_values = stratum_action_values(
            source, self.treatment, self.outcome, self._context, self.n_actions
        )
        self.values = [
            transport_value(
                a,
                source,
                self.treatment,
                self.outcome,
                self.adjustment,
                self.transport,
                target_covariates,
            )
            for a in range(self.n_actions)
        ]
        self._best_action = greedy_action(self.values)
        return self

    def act(self, observation: dict[str, Any]) -> int:
        """Contextual policy ``argmax_a E_target[Y | do(A=a), Z=z, W=w]`` at the adjustment and
        transport values in ``observation`` (supplied by name, e.g. ``{"Z": 1, "W": 0}``).

        The target reweighting that :meth:`fit` applies is a statement about *P(W)*, not about the
        outcome mechanism: under the S-admissibility this agent checks up front,
        ``E_target[Y | do(a), z, w] = E_source[Y | a, z, w]``, so the per-unit decision carries
        across the shift with no reweighting at all — only the marginal needs one. With none of the
        conditioning variables supplied, or a cell never logged in the source, the transported
        marginal decision is returned; a partial context raises.
        """
        return stratum_action(self._stratum_values, observation, self._context, self._best_action)


class DiscoveryBackdoorAgent(BatchAgent):
    """Learns the structure: discovers the causal skeleton from data, orients it with the known
    temporal tier order (covariates precede treatment precede outcome — standard in DTR/medicine),
    takes the treatment's earlier-tier neighbours as the back-door set, then adjusts. Extends
    :class:`BackdoorAdjustedAgent`, which is handed the graph, to learn it. Fitted with
    :meth:`discover_and_fit`.

    The *discovered* adjustment set is also the policy's context: :meth:`act` returns
    ``argmax_a Ehat[Y | do(a), Z=z]`` over the variables discovery selected."""

    def __init__(
        self,
        n_actions: int,
        *,
        variables: Sequence[str],
        treatment: str = "A",
        outcome: str = "Y",
    ) -> None:
        self.n_actions = n_actions
        self.variables = tuple(variables)
        self.treatment = treatment
        self.outcome = outcome
        self.adjustment: tuple[str, ...] = ()
        self._best_action = 0
        self.values: list[float] = [0.0] * n_actions
        self._stratum_values: dict[tuple[Any, ...], tuple[float, ...]] = {}

    def discover_and_fit(
        self,
        data: Mapping[str, np.ndarray],
        *,
        tiers: Sequence[Sequence[str]],
        threshold: float = 0.01,
    ) -> DiscoveryBackdoorAgent:
        """Discover the skeleton, orient it by the temporal ``tiers`` (ordered groups, earliest
        first), take the treatment's earlier-tier neighbours as the back-door set, and adjust.
        Returns ``self``.

        Temporal tiering is standard domain knowledge in DTR / medicine and makes adjustment-set
        recovery reliable (pure interventional edge-orientation was not, on this graph).

        Variables in tiers after the treatment's, the outcome among them, are left out of the
        search. Nothing later can be a parent of the treatment or of its covariates, so nothing
        later is needed to separate them; and the outcome may then be continuous. Every variable
        that is searched must be integer-coded.
        """
        tier_of = {v: i for i, group in enumerate(tiers) for v in group}
        later = {v for v, tier in tier_of.items() if tier > tier_of[self.treatment]}
        searched = [v for v in self.variables if v not in later]
        cpdag = discover(data, searched, threshold=threshold)
        neighbours: set[str] = set()
        for a, b in cpdag.directed_edges:
            if self.treatment in (a, b):
                neighbours.update({a, b} - {self.treatment})
        for edge in cpdag.undirected_edges:
            if self.treatment in edge:
                neighbours.update(v for v in edge if v != self.treatment)
        adj = [v for v in neighbours if tier_of[v] < tier_of[self.treatment]]
        self.adjustment = tuple(sorted(adj))
        self.values = [
            backdoor_value(a, data, self.treatment, self.outcome, self.adjustment)
            for a in range(self.n_actions)
        ]
        self._best_action = greedy_action(self.values)
        self._stratum_values = stratum_action_values(
            data, self.treatment, self.outcome, self.adjustment, self.n_actions
        )
        return self

    def act(self, observation: dict[str, Any]) -> int:
        """Contextual policy ``argmax_a Ehat[Y | do(A=a), Z=z]`` over the *discovered* adjustment
        set, at the values in ``observation`` (supplied by name, e.g. ``{"Z": 1}``).

        With none of the discovered variables supplied — or an empty discovered set, or a stratum
        never logged — the marginal decision ``argmax_a E[Y | do(a)]`` is returned; a partial
        context raises.
        """
        return stratum_action(self._stratum_values, observation, self.adjustment, self._best_action)

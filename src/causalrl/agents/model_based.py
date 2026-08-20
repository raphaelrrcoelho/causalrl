"""Plan inside a *learned* SCM: fit the world model, then act in it.

Every other planner in :mod:`causalrl.agents.mbrl` reads an adjusted-value table straight off the
data. This one fits a :class:`~causalrl.scm.scm.StructuralCausalModel` with
:func:`~causalrl.scm.fit.fit_scm` and plans inside it, which is what makes the model-based half of
`CausalMBRLAgent` literal rather than nominal.

Planning is model-predictive control: score candidate action sequences by Monte-Carlo rollout in
the model, play the first action of the best one, re-plan on the next observation. At
``plan_horizon=1`` that reduces exactly to ``argmax_a E[Y | do(A=a)]``, so the one-step mode is
checkable against the back-door planner without a separate code path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from causalrl.scm.fit import fit_scm

if TYPE_CHECKING:  # pragma: no cover - typing only
    from causalrl.scm.fit import FitReport
    from causalrl.scm.graph import CausalGraph
    from causalrl.scm.scm import StructuralCausalModel

__all__ = ["ModelBasedAgent"]


class ModelBasedAgent:
    """Fit an SCM from offline data and plan in it.

    ``plan_horizon=1`` values each action by ``E[outcome | do(treatment=a)]`` under the fitted
    model. ``plan_horizon>1`` additionally requires ``state``/``next_state`` — the one-step
    dynamics to unroll — and plans by rollout (Task 4).
    """

    def __init__(
        self,
        n_actions: int,
        *,
        graph: CausalGraph,
        treatment: str = "A",
        outcome: str = "Y",
        plan_horizon: int = 1,
        state: Sequence[str] | None = None,
        next_state: Sequence[str] | None = None,
        n_rollouts: int = 512,
        candidates: int = 64,
        seed: int = 0,
    ) -> None:
        if plan_horizon < 1:
            raise ValueError(f"plan_horizon must be >= 1, got {plan_horizon}")
        if plan_horizon > 1 and (state is None or next_state is None):
            raise ValueError(
                "plan_horizon > 1 requires state and next_state (the one-step dynamics to "
                "unroll); without them there is nothing to roll forward"
            )
        self.n_actions = n_actions
        self.graph = graph
        self.treatment = treatment
        self.outcome = outcome
        self.plan_horizon = plan_horizon
        self.state = tuple(state or ())
        self.next_state = tuple(next_state or ())
        self.n_rollouts = n_rollouts
        self.candidates = candidates
        self.seed = seed
        self.scm: StructuralCausalModel | None = None
        self.fit_report: FitReport | None = None
        self.values: list[float] = [0.0] * n_actions

    def fit(self, data: Mapping[str, np.ndarray]) -> ModelBasedAgent:
        """Learn the world model from offline data."""
        self.scm = fit_scm(data, graph=self.graph, seed=self.seed)
        self.fit_report = self.scm.fit_report
        return self

    def _require_model(self) -> StructuralCausalModel:
        if self.scm is None:
            raise RuntimeError("call fit(data) before act(): there is no model to plan in")
        return self.scm

    def _one_step_value(self, action: int) -> float:
        scm = self._require_model()
        sample = scm.do({self.treatment: action}).see(self.n_rollouts, seed=self.seed)
        return float(sample[self.outcome].float().mean().item())

    def act(self, observation: dict[str, Any]) -> int:
        """Plan in the fitted model and return the action to play."""
        self._require_model()
        if self.plan_horizon > 1:
            raise NotImplementedError(
                f"plan_horizon={self.plan_horizon} > 1 is not implemented yet: act() only plans "
                "one step (plan_horizon=1) so far; multi-step rollout planning lands in a later "
                "task"
            )
        self.values = [self._one_step_value(a) for a in range(self.n_actions)]
        return int(np.argmax(np.asarray(self.values)))

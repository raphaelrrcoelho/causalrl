"""Plan inside a *learned* SCM: fit the world model, then act in it.

Every other planner in :mod:`causalrl.agents.mbrl` reads an adjusted-value table straight off the
data. This one fits a :class:`~causalrl.scm.scm.StructuralCausalModel` with
:func:`~causalrl.scm.fit.fit_scm` and plans inside it, which is what makes the model-based half of
`CausalMBRLAgent` literal rather than nominal.

``act`` dispatches on whether dynamics were declared, not on ``plan_horizon``. Without
``state``/``next_state`` (bandit mode) there is nothing to roll forward, so every action is
valued by the marginal ``E[outcome | do(treatment=a)]`` under the fitted model. With
``state``/``next_state`` declared, ``act`` instead plans by model-predictive control from the
*observed* state at every horizon, including ``plan_horizon=1``: score candidate action
sequences by Monte-Carlo rollout in the model, play the first action of the best one, re-plan on
the next observation. The marginal route averages over whatever mix of states the fitted data
contains, so once an action's payoff is state-dependent it can favour the wrong action for the
wrong reason; planning from the observed state does not.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.distributions import Normal

from causalrl.scm.fit import fit_scm
from causalrl.scm.unrolled import build_unrolled_scm, transition_from_scm

if TYPE_CHECKING:  # pragma: no cover - typing only
    from causalrl.scm.fit import FitReport
    from causalrl.scm.graph import CausalGraph
    from causalrl.scm.scm import StructuralCausalModel

__all__ = ["ModelBasedAgent"]


class ModelBasedAgent:
    """Fit an SCM from offline data and plan in it.

    Without ``state``/``next_state`` (bandit mode, so ``plan_horizon`` must be ``1``), ``act``
    values each action by the marginal ``E[outcome | do(treatment=a)]`` under the fitted model.
    With ``state``/``next_state`` declared, ``act`` instead plans by rollout at every horizon
    (including ``plan_horizon=1``) starting from the observed state — model-predictive control:
    score candidate action sequences by Monte-Carlo rollout in the fitted model, play the first
    action of the best one. Rollout planning requires the outcome's only parents to be the state
    variable and the treatment: any other parent is not rolled forward, so ``act`` refuses rather
    than guess (see ``_require_supported_outcome``).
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
        if (state is None) != (next_state is None):
            raise ValueError(
                f"state and next_state must be declared together: got state={state!r}, "
                f"next_state={next_state!r}. Declaring one without the other leaves the "
                "one-step dynamics half-specified -- pass both (for rollout planning) or "
                "neither (bandit mode)."
            )
        if plan_horizon > 1 and state is None:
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

    def _require_supported_outcome(self) -> None:
        """Refuse the MPC route when the outcome has a parent rollout planning can't supply.

        ``_sequence_value`` builds parent values for the outcome mechanism from only
        ``{state[0], treatment}``. Any other parent -- a confounder, a second state variable --
        is not rolled forward by the fitted transition, so there is no correct value to hand it.
        Checked once, when ``act`` enters the MPC route, so the failure is a clear message naming
        the offending parent(s) rather than a bare ``KeyError`` raised from inside the fitted
        mechanism partway through a rollout.
        """
        scm = self._require_model()
        allowed = {self.state[0], self.treatment}
        extra = sorted(set(scm.mechanisms[self.outcome].parents) - allowed)
        if extra:
            raise ValueError(
                f"rollout planning does not support outcome {self.outcome!r} parent(s) {extra}: "
                "they are not rolled forward by the fitted transition, so there is no correct "
                "value to supply for them. Rollout planning (state/next_state declared) "
                f"requires the outcome's only parents to be the state variable "
                f"{self.state[0]!r} and the treatment {self.treatment!r}."
            )

    def _one_step_value(self, action: int) -> float:
        scm = self._require_model()
        sample = scm.do({self.treatment: action}).see(self.n_rollouts, seed=self.seed)
        return float(sample[self.outcome].float().mean().item())

    def _candidate_sequences(self) -> list[tuple[int, ...]]:
        """All action sequences when the tree is small, a random sample otherwise.

        The random-sample branch draws the usual bulk sample, then -- only if some first action
        is completely absent from it -- reassigns one spare duplicate slot per missing action so
        every first action always gets at least one candidate evaluated. Left unpatched, a first
        action absent from the draw gets a silent ``-inf`` value in ``act`` and can never be
        chosen, purely by chance of the draw. A slot is only reassigned if its head already has
        another representative, so patching in a missing action never deletes another action's
        only remaining one -- and when nothing is missing (the common case), the returned
        sequences are exactly the original draw.
        """
        total = self.n_actions**self.plan_horizon
        if total <= self.candidates:
            return list(product(range(self.n_actions), repeat=self.plan_horizon))
        rng = np.random.default_rng(self.seed)
        drawn = rng.integers(0, self.n_actions, size=(self.candidates, self.plan_horizon))
        sequences = [tuple(int(a) for a in row) for row in drawn]
        counts: dict[int, int] = {}
        for seq in sequences:
            counts[seq[0]] = counts.get(seq[0], 0) + 1
        missing = [a for a in range(self.n_actions) if a not in counts]
        for a in missing:
            victim = next((i for i, seq in enumerate(sequences) if counts[seq[0]] > 1), None)
            if victim is None:
                break  # candidates < n_actions: no spare slot left to reassign, best effort
            counts[sequences[victim][0]] -= 1
            tail = rng.integers(0, self.n_actions, size=self.plan_horizon - 1)
            sequences[victim] = (a, *(int(t) for t in tail))
            counts[a] = counts.get(a, 0) + 1
        return sequences

    def _sequence_value(self, sequence: Sequence[int], start: float) -> float:
        """Expected summed outcome of playing ``sequence`` from ``start`` in the fitted model."""
        scm = self._require_model()
        transition = transition_from_scm(
            scm, state=self.state, action=self.treatment, next_state=self.next_state
        )
        # The unrolled chain's per-step exogenous MUST be the next_state mechanism's own fitted
        # noise, not build_unrolled_scm's default point-mass-at-zero: a non-invertible (e.g.
        # TabularCPT) mechanism reads that argument as a Uniform(0, 1) inverse-CDF quantile, not
        # as additive noise, so a constant zero deterministically replays its smallest observed
        # level at every step regardless of the parents -- the state chain would never advance.
        unrolled = build_unrolled_scm(
            transition,
            horizon=self.plan_horizon,
            state0_dist=Normal(
                torch.tensor([start]),  # type: ignore[reportPrivateImportUsage]
                torch.tensor([1e-6]),  # type: ignore[reportPrivateImportUsage]
            ),
            latents={},
            actions=list(sequence),
            process_noise_dist=scm.exogenous[self.next_state[0]],
        )
        chain = unrolled.see(self.n_rollouts, seed=self.seed)
        reward = scm.mechanisms[self.outcome]
        reward_noise = scm.exogenous[self.outcome]
        total = 0.0
        # Same noise-contract fix as the transition above, applied to the reward: a discrete
        # (e.g. binary) outcome is also fit non-invertibly, so `noise` must be a real draw from
        # its own fitted exogenous distribution, not a constant zero -- else every row silently
        # reads back as the outcome's smallest observed level regardless of its parents. One
        # fork_rng span for the whole call (mirrors StructuralCausalModel._sample_exogenous) so
        # each step below draws distinct, but still `self.seed`-reproducible, noise.
        generator = torch.Generator()  # type: ignore[reportPrivateImportUsage]
        generator.manual_seed(self.seed)
        with torch.random.fork_rng():  # type: ignore[reportUnknownMemberType]
            torch.random.set_rng_state(generator.get_state())  # type: ignore[reportUnknownMemberType]
            for step, action in enumerate(sequence):
                states = chain[f"state_{step}"].reshape(-1)
                n = states.shape[0]
                parent_values = {
                    self.state[0]: states,
                    self.treatment: torch.full_like(  # type: ignore[reportPrivateImportUsage]
                        states, float(action)
                    ),
                }
                noise = reward_noise.sample((n,)).reshape(n).float()  # type: ignore[reportPrivateImportUsage]
                total += float(reward(parent_values, noise).float().mean().item())
        return total

    def act(self, observation: dict[str, Any]) -> int:
        """Plan in the fitted model and return the action to play.

        Bandit mode (no ``state`` declared): ``argmax_a E[outcome | do(treatment=a)]``,
        marginalised over the fitted state distribution -- unchanged since before multi-step
        planning existed. Once ``state``/``next_state`` are declared, every horizon (including
        ``plan_horizon=1``) instead plans by MPC from ``observation``'s state: score candidate
        action sequences by Monte-Carlo rollout in the model, play the first action of the best
        one.
        """
        self._require_model()
        if not self.state:
            self.values = [self._one_step_value(a) for a in range(self.n_actions)]
            return int(np.argmax(np.asarray(self.values)))

        self._require_supported_outcome()
        start = float(observation[self.state[0]])
        best_by_action: dict[int, float] = {}
        for sequence in self._candidate_sequences():
            value = self._sequence_value(sequence, start)
            head = sequence[0]
            if head not in best_by_action or value > best_by_action[head]:
                best_by_action[head] = value
        self.values = [best_by_action.get(a, float("-inf")) for a in range(self.n_actions)]
        return int(np.argmax(np.asarray(self.values)))

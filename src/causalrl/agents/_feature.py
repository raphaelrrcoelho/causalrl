"""The shared half of the fitted backups: an encoder, a transition buffer, and the acting rules.

:class:`~causalrl.agents.fitted.FittedQIteration` and
:class:`~causalrl.agents.bounded_fitted.BoundedFittedQIteration` differ in what they fit (a point Q
versus an envelope) and agree on everything around it: states are encoded feature vectors, the
online hooks buffer :class:`~causalrl.state.FeatureTransition`\\ s, the tabular hook is refused, the
step is read from ``observation["t"]``, and ties are broken uniformly at random.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from causalrl._typing import FloatArray
from causalrl.agents._common import step_of
from causalrl.agents.base import BatchAgent
from causalrl.estimate.nuisance import Regressor, RidgeRegressor
from causalrl.state import FeatureTransition, StateEncoder

__all__ = ["FeatureBackupAgent"]


class FeatureBackupAgent(BatchAgent):
    """Base of the finite-horizon backups over encoded state features."""

    _unfit_message = "has no plan yet: call fit() after supplying transitions."

    def __init__(
        self,
        n_actions: int,
        horizon: int,
        encoder: StateEncoder,
        *,
        regressor: Callable[[], Regressor] | None,
        seed: int | None,
    ) -> None:
        if n_actions < 1:
            raise ValueError(f"n_actions={n_actions} must be at least 1")
        if horizon < 1:
            raise ValueError(f"horizon={horizon} must be at least 1")
        self.n_actions = n_actions
        self.horizon = horizon
        self.encoder = encoder
        self._make_regressor: Callable[[], Regressor] = (
            regressor if regressor is not None else RidgeRegressor
        )
        self._buffer: list[FeatureTransition] = []
        self._fitted = False
        self._rng = np.random.default_rng(seed)

    def observe(self, transition: FeatureTransition) -> None:
        """Add one feature-typed transition to the buffer and invalidate the current fit."""
        self._buffer.append(transition)
        self._fitted = False

    def buffered_transitions(self) -> tuple[FeatureTransition, ...]:
        """The transitions observed so far and not yet discarded by a ``fit(transitions=...)``.

        The online buffer is otherwise write-only: a caller driving this agent through
        :meth:`observe_step` had no way to see what it had actually collected, which makes
        "did my driver wire the hook up correctly" unanswerable without reaching into a private
        attribute.
        """
        return tuple(self._buffer)

    def observe_transition(self, state: int, action: int, next_state: int, done: bool) -> None:
        """Refused: this agent's states are feature vectors, not indices.

        The tabular hook is overridden rather than left as the inherited no-op, which would accept
        the call and silently discard the transition. Encode the endpoints and call
        :meth:`observe` with a :class:`~causalrl.state.FeatureTransition` instead.
        """
        raise NotImplementedError(
            f"{type(self).__name__} takes feature-typed transitions: the inherited "
            "observe_transition(state: int, ...) hook cannot express a continuous state, and "
            "accepting it here would silently drop the transition. Encode both endpoints with "
            "this agent's encoder and call observe(FeatureTransition(...))."
        )

    def observe_step(
        self,
        observation: dict[str, Any],
        action: int,
        reward: float,
        next_observation: dict[str, Any],
        done: bool,
    ) -> None:
        """Encode both endpoints with this agent's encoder and buffer the transition.

        The feature-space answer to the tabular hook: a driver hands over raw observations and the
        agent encodes them, so :func:`causalrl.eval.harness.run_episodes` can drive this agent
        without knowing anything about its state representation.
        """
        self.observe(
            FeatureTransition(
                state=self.encoder.encode(observation),
                action=action,
                reward=float(reward),
                next_state=self.encoder.encode(next_observation),
                done=done,
            )
        )

    def _encode_one(self, observation: Mapping[str, Any]) -> FloatArray:
        """``observation`` as a ``(1, dim)`` feature row."""
        return np.asarray(self.encoder.encode(observation), dtype=np.float64).reshape(1, -1)

    def _step_of(self, observation: object) -> int:
        """The 1-indexed backup step for ``observation["t"]`` (0-indexed), clamped to the horizon.

        Matches :meth:`causalrl.DOVI.act`; an observation with no ``"t"`` (a bare vector) is at
        step 1.
        """
        return step_of(observation, self.horizon)

    def _break_tie(self, scores: FloatArray) -> int:
        """An action with the highest score, uniformly at random among ties (to ``1e-12``)."""
        best = float(scores.max())
        winners = [a for a in range(self.n_actions) if float(scores[a]) >= best - 1e-12]
        return int(self._rng.choice(winners))

    def _require_fit(self) -> None:
        if not self._fitted:
            raise RuntimeError(f"{type(self).__name__} {self._unfit_message}")

"""One step loop for every rollout: reset, act, step, and reset again at each episode's end.

:func:`~causalrl.data.dataset.generate_logs` (a tabular log under the behavior policy) and
:func:`~causalrl.data.transitions.collect_transitions` (vector observations for the dynamics
graph) record different things from the same loop; :func:`iter_steps` is that loop, so the two
cannot disagree about seeding or about what ends an episode.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

__all__ = ["Step", "iter_steps"]


class Step(NamedTuple):
    """One environment step: the observation acted on, the action, and what came back."""

    observation: Any
    action: Any
    reward: float
    next_observation: Any
    terminated: bool
    truncated: bool


def iter_steps(
    env: Any,
    policy: Callable[[Any], Any],
    *,
    n_steps: int | None = None,
    n_episodes: int | None = None,
    seed: int | None = None,
) -> Iterator[Step]:
    """Yield the steps of ``env`` under ``policy`` until ``n_steps`` steps or ``n_episodes`` end.

    Give exactly one budget. The first reset carries ``seed``; later resets continue the env's own
    stream, so one seed fixes the whole run. An episode ends on ``terminated`` or ``truncated``.
    """
    if (n_steps is None) == (n_episodes is None):
        raise ValueError("give exactly one of n_steps and n_episodes")
    budget = n_steps if n_steps is not None else n_episodes
    assert budget is not None
    if budget <= 0:
        raise ValueError(f"the step or episode budget must be positive; got {budget}")
    observation, _ = env.reset(seed=seed)
    steps = episodes = 0
    while True:
        action = policy(observation)
        next_observation, reward, terminated, truncated, _ = env.step(action)
        yield Step(
            observation, action, float(reward), next_observation, bool(terminated), bool(truncated)
        )
        steps += 1
        ended = bool(terminated or truncated)
        episodes += ended
        if (n_steps is not None and steps >= n_steps) or (
            n_episodes is not None and episodes >= n_episodes
        ):
            return
        observation = env.reset()[0] if ended else next_observation

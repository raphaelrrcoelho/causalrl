"""Hand augmented transitions to the learner that will train on them.

Augmentation is only useful inside someone else's training loop, so the output has to land in the
data structures those loops already read. Two targets:

* :func:`to_arrays` -- the plain ``observations / actions / rewards / next_observations /
  terminals`` dict every transition-level learner can take (CleanRL-style loops, custom FQI).
* :func:`add_to_replay_buffer` -- a Stable-Baselines3 ``ReplayBuffer`` (or anything with its
  ``add(obs, next_obs, action, reward, done, infos)`` signature), row by row. Duck-typed: SB3 is
  never imported here.

d3rlpy is deliberately not a target. Its ``MDPDataset`` is episode-structured and derives each
transition's next observation from the following step, so a set of independent transitions can
only enter as one-step episodes -- whose final step d3rlpy turns into a spurious self-transition
with zero reward. Use d3rlpy's own transition-level replay buffer for online algorithms, fed through
:func:`to_arrays`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from causalrl.dynamics.transitions import FactoredTransitions

__all__ = ["add_to_replay_buffer", "to_arrays"]


def to_arrays(data: FactoredTransitions) -> dict[str, np.ndarray[Any, Any]]:
    """Columns named the way offline-RL code names them (float32 observations)."""
    return {
        "observations": data.states.astype(np.float32),
        "actions": np.asarray(data.actions),
        "rewards": data.rewards.astype(np.float32),
        "next_observations": data.next_states.astype(np.float32),
        "terminals": data.dones.astype(np.float32),
    }


def add_to_replay_buffer(buffer: Any, data: FactoredTransitions) -> int:
    """Append every transition to an SB3-style replay buffer; returns the number added.

    Each row goes in as a single-environment step (``n_envs == 1`` buffers): observations and
    actions get a leading env axis, ``infos`` is ``[{}]``. A discrete action is passed as a
    one-element integer array, which is what SB3 stores for a ``Discrete`` action space.
    """
    if getattr(buffer, "n_envs", 1) != 1:
        raise ValueError("add_to_replay_buffer writes single-env steps; use a buffer with n_envs=1")
    actions = np.asarray(data.actions)
    for i in range(len(data)):
        action = actions[i : i + 1] if data.discrete else actions[i : i + 1, :]
        buffer.add(
            data.states[i : i + 1].astype(np.float32),
            data.next_states[i : i + 1].astype(np.float32),
            action,
            data.rewards[i : i + 1].astype(np.float32),
            data.dones[i : i + 1],
            [{}],
        )
    return len(data)

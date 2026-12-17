from typing import Any

from causalrl.agents.base import Agent
from causalrl.data.rollout import iter_steps


def run_episodes(agent: Agent, env: Any, n_episodes: int, seed: int) -> list[float]:
    """Run an agent on a finite-horizon env for n_episodes, returning per-episode returns.

    The agent acts each step, is updated with the step reward, and is shown the transition via
    ``observe_step`` -- the representation-neutral hook, so an agent whose states are feature
    vectors can be driven by this harness too; the tabular default forwards to
    ``observe_transition`` unchanged. The per-episode return is the sum of step rewards
    (terminal-reward envs put it all on the last step).
    """
    returns: list[float] = []
    ep_return = 0.0
    for step in iter_steps(env, agent.act, n_episodes=n_episodes, seed=seed):
        done = step.terminated or step.truncated
        agent.update(step.observation, step.action, step.reward)
        agent.observe_step(step.observation, step.action, step.reward, step.next_observation, done)
        ep_return += step.reward
        if done:
            returns.append(ep_return)
            ep_return = 0.0
    return returns

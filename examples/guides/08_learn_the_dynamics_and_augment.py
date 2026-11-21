"""Task guide 8: learn the dynamics graph, train on what matters, and augment the rest.

The other guides ask a causal question about a decision. This one asks it about the environment,
and spends the answer inside an ordinary training loop. `DistractorReachEnv` has seven state
coordinates -- the position `x`, the `wind` pushing it, a `lamp` the action also moves, a `shadow`
that tracks `x`, and three noise processes -- and a reward that reads only `x`. The logging policy
mostly stands still, so the logs barely say what moving does.

1. `learn_dynamics_graph` recovers the one-step graph from the logs alone -- up to the odd spurious
   edge at this sample size, which matters only if it reaches the reward.
2. `partition_state` reads the action-sufficient state off it: `(x, wind)`. Everything else can go.
3. `counterfactual_actions` replays every logged step under the two actions not taken, with the
   step's own abducted noise, through a model fitted on that graph.

Fitted Q-iteration (a dozen lines below; any off-policy learner would do) is then trained four ways
and scored on fresh episodes. The fourth is the guide's negative: the same augmentation through a
graph missing one true edge, `a -> x'`. The fidelity gate passes it -- the mechanism still fits
well -- and the policy it produces is the worst of the four. The graph is the assumption.

Run: python examples/guides/08_learn_the_dynamics_and_augment.py
"""

from __future__ import annotations

import numpy as np

from causalrl import (
    DistractorReachEnv,
    DynamicsGraph,
    FactoredTransitions,
    collect_transitions,
    counterfactual_actions,
    fit_dynamics_model,
    learn_dynamics_graph,
    partition_state,
)

N_LOGGED = 300
SEEDS = (0, 1, 2)
GAMMA = 0.9


def features(states: np.ndarray) -> np.ndarray:
    """Quadratic features: enough to represent a value that is quadratic in position."""
    return np.column_stack([np.ones(len(states)), states, states**2])


def fitted_q_iteration(data: FactoredTransitions, keep: list[int], iters: int = 60) -> np.ndarray:
    """Plain FQI with one ridge regression per action; returns the weights, ``(n_actions, k)``."""
    phi, phi_next = features(data.states[:, keep]), features(data.next_states[:, keep])
    actions = np.asarray(data.actions)
    weights = np.zeros((3, phi.shape[1]))
    for _ in range(iters):
        target = data.rewards + GAMMA * (phi_next @ weights.T).max(axis=1) * ~data.dones
        for a in range(3):
            rows = actions == a
            gram = phi[rows].T @ phi[rows] + 1e-2 * np.eye(phi.shape[1])
            weights[a] = np.linalg.lstsq(gram, phi[rows].T @ target[rows], rcond=None)[0]
    return weights


def average_return(weights: np.ndarray, keep: list[int], *, shadow_coef: float = 1.0) -> float:
    env = DistractorReachEnv(shadow_coef=shadow_coef)
    total = 0.0
    for episode in range(30):
        obs, _ = env.reset(seed=1_000 + episode)
        done = False
        while not done:
            action = int(np.argmax(features(obs[None, keep]) @ weights.T))
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
    return total / 30


def without_action_edge(graph: DynamicsGraph) -> DynamicsGraph:
    parents = {
        out: sorted(pa - {"a"}) if out == "x'" else sorted(pa) for out, pa in graph.parents.items()
    }
    return DynamicsGraph.from_parents(graph.state_names, graph.action_names, parents)


def main() -> None:
    env = DistractorReachEnv(seed=0)
    everything = list(range(len(env.state_names)))
    rng = np.random.default_rng(0)

    def logging_policy(_: np.ndarray) -> int:
        return int(rng.choice(3, p=[0.1, 0.8, 0.1]))  # mostly "stay"

    scores: dict[str, list[float]] = {
        "full state": [],
        "action-sufficient state": [],
        "  + counterfactual actions": [],
        "  + counterfactuals, wrong graph": [],
    }
    shifted: list[tuple[float, float]] = []
    for seed in SEEDS:
        logs = collect_transitions(
            env, N_LOGGED, seed=seed, policy=logging_policy, state_names=env.state_names
        )
        graph = learn_dynamics_graph(logs)
        partition = partition_state(graph)
        keep = list(partition.indices)
        if seed == SEEDS[0]:
            print(f"learned from {N_LOGGED} logged steps:\n{graph}\n\n{partition}\n")
            truth = partition_state(env.true_graph())
            assert partition.sufficient == truth.sufficient, "the abstraction should be exact"

        full = fitted_q_iteration(logs, everything)
        reduced = fitted_q_iteration(logs, keep)
        augmented = counterfactual_actions(
            logs, fit_dynamics_model(logs, graph), include_factual=True
        )
        wrong_model = fit_dynamics_model(logs, without_action_edge(graph))
        misled = counterfactual_actions(logs, wrong_model, include_factual=True)

        scores["full state"].append(average_return(full, everything))
        scores["action-sufficient state"].append(average_return(reduced, keep))
        scores["  + counterfactual actions"].append(
            average_return(fitted_q_iteration(augmented, keep), keep)
        )
        scores["  + counterfactuals, wrong graph"].append(
            average_return(fitted_q_iteration(misled, keep), keep)
        )
        shifted.append(
            (
                average_return(full, everything, shadow_coef=-1.0),
                average_return(reduced, keep, shadow_coef=-1.0),
            )
        )

    print(f"average episode return over {len(SEEDS)} log seeds (higher is better; 50 steps):")
    for name, values in scores.items():
        print(f"  {name:<34} {np.mean(values):8.1f}")
    full_shift = np.mean([a for a, _ in shifted])
    reduced_shift = np.mean([b for _, b in shifted])
    print(
        "\nat deployment the shadow's mechanism flips (shadow = -x):"
        f"\n  full state {np.mean(scores['full state']):.1f} -> {full_shift:.1f};"
        f" action-sufficient state {np.mean(scores['action-sufficient state']):.1f} ->"
        f" {reduced_shift:.1f} (it never reads the shadow)"
    )

    mean = {k: float(np.mean(v)) for k, v in scores.items()}
    assert mean["action-sufficient state"] > mean["full state"], "the abstraction should help"
    assert mean["  + counterfactual actions"] > mean["action-sufficient state"], "so should CFs"
    assert mean["  + counterfactuals, wrong graph"] < mean["action-sufficient state"], (
        "a missing action edge must make counterfactual augmentation hurt, not help"
    )
    assert reduced_shift == mean["action-sufficient state"], "the abstraction ignores the shadow"
    print("OK — graph learned, state reduced, data augmented; and the wrong graph shown to hurt")


if __name__ == "__main__":
    main()

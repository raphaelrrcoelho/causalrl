"""Does the causal structure earn its place in a *planned* policy?

    uv run python examples/plan_in_model_gate.py

The kill gate for sub-project 4, lifting `fit_scm`'s oracle gate from estimand error to policy
regret. Two world models are fitted from the same rows by the same fitter with the same seed,
differing only in the graph they are given:

* **causal** -- ``Z -> A``, ``Z -> Y``, ``A -> Y``: the confounder is a parent of the reward.
* **wrong structure** -- ``A -> Y`` alone: L1-equivalent on ``E[Y|A]``, causally wrong.

Each fitted model is planned in, and the resulting action is scored against the true
interventional means of `SimpsonBandit` (``E[Y|do(A=0)] = 0.40``, ``E[Y|do(A=1)] = 0.50``).
PASS requires the per-seed regret gap's 95% CI to exclude 0.
"""

from __future__ import annotations

import numpy as np

from causalrl.agents.model_based import ModelBasedAgent
from causalrl.envs.suite.simpson_bandit import SimpsonBandit
from causalrl.scm.graph import CausalGraph

TRUE_VALUES = {0: 0.40, 1: 0.50}
BEST_VALUE = max(TRUE_VALUES.values())


def _regret(action: int) -> float:
    return BEST_VALUE - TRUE_VALUES[action]


def run_structure_gate(n_seeds: int = 10, n: int = 20_000) -> dict[str, float]:
    env = SimpsonBandit(seed=0)
    wrong = CausalGraph(directed_edges=[("A", "Y")])

    gaps: list[float] = []
    causal_regrets: list[float] = []
    wrong_regrets: list[float] = []
    for seed in range(n_seeds):
        data = env.sample(n, seed=seed)
        causal_action = ModelBasedAgent(2, graph=env.graph, seed=seed).fit(data).act({"Z": 0})
        wrong_data = {"A": data["A"], "Y": data["Y"]}
        wrong_action = ModelBasedAgent(2, graph=wrong, seed=seed).fit(wrong_data).act({})
        causal_regrets.append(_regret(causal_action))
        wrong_regrets.append(_regret(wrong_action))
        gaps.append(wrong_regrets[-1] - causal_regrets[-1])

    array = np.asarray(gaps, dtype=float)
    half_width = 1.96 * array.std(ddof=1) / np.sqrt(array.size) if array.size > 1 else 0.0
    ci_low, ci_high = float(array.mean() - half_width), float(array.mean() + half_width)
    return {
        "causal_regret": float(np.mean(causal_regrets)),
        "wrong_structure_regret": float(np.mean(wrong_regrets)),
        "gap_mean": float(array.mean()),
        "gap_ci_low": ci_low,
        "gap_ci_high": ci_high,
        "passed": bool(ci_low > 0.0),
    }


if __name__ == "__main__":
    result = run_structure_gate()
    print(
        f"causal={result['causal_regret']:.4f}  "
        f"wrong_structure={result['wrong_structure_regret']:.4f}  "
        f"gap={result['gap_mean']:+.4f} "
        f"95% CI [{result['gap_ci_low']:+.4f}, {result['gap_ci_high']:+.4f}]  "
        f"passed={result['passed']}"
    )

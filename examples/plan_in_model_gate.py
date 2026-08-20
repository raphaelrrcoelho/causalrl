"""Does the causal structure earn its place in a *planned* policy?

    uv run python examples/plan_in_model_gate.py

The kill gate for sub-project 4, lifting `fit_scm`'s oracle gate from estimand error to policy
regret. Two world models are fitted from the same rows by the same fitter with the same seed,
differing only in the graph they are given:

* **causal** -- ``Z -> A``, ``Z -> Y``, ``A -> Y``: the confounder is a parent of the reward.
* **wrong structure** -- ``A -> Y`` alone: L1-equivalent on ``E[Y|A]``, causally wrong.

Each fitted model is planned in, and the resulting action is scored against `SimpsonBandit`'s own
exact interventional means (``true_action_value``, read live rather than copied as a literal here,
so the gate can't silently score against stale truth if the env's reward constants ever change).

PASS requires BOTH the per-seed regret gap's 95% CI to exclude 0 AND the causal model to win on
every seed (``n_seeds_causal_won == n_seeds``). The CI alone is not enough: on a 3-valued regret
metric, a model that wins barely more than half the seeds can still push ``gap_ci_low`` above 0,
which is not what "the structure earns its place" is supposed to mean.

A second, unconfounded regime is the negative control: ``randomized=True`` builds the log with the
treatment assigned independently of ``Z`` -- half the rows under ``do(A=0)``, half under
``do(A=1)`` (mirrors ``examples/learned_scm_policy.py``'s ``randomized_log``). With no confounding
to correct, the wrong-structure model's missing ``Z`` edge should cost nothing, so the gap there is
expected to be statistically indistinguishable from 0. Without this control, a gap in the confounded
regime alone would not show that confounding -- rather than some other artifact of the wrong-graph
construction -- is what produced it.
"""

from __future__ import annotations

import numpy as np

from causalrl.agents.model_based import ModelBasedAgent
from causalrl.envs.suite.simpson_bandit import SimpsonBandit
from causalrl.scm.graph import CausalGraph


def _randomized_log(env: SimpsonBandit, n: int, seed: int) -> dict[str, np.ndarray]:
    """An unconfounded log: half under ``do(A=0)``, half under ``do(A=1)``.

    ``A`` is assigned independently of ``Z`` by construction -- each half is a genuine draw from
    the env's own mechanism under a point intervention, not fabricated data. The two halves draw
    from disjoint seeds (``2 * seed``, ``2 * seed + 1``), so across the whole ``n_seeds`` loop no
    two outer-loop seeds' draws share an underlying random stream -- each seed's gap stays an
    independent replicate, which the CI's independence assumption relies on.
    """
    half = n // 2
    control = env.sample_do({"A": 0}, half, seed=2 * seed)
    treated = env.sample_do({"A": 1}, n - half, seed=2 * seed + 1)
    return {name: np.concatenate([control[name], treated[name]]) for name in control}


def run_structure_gate(
    n_seeds: int = 10, n: int = 20_000, *, randomized: bool = False
) -> dict[str, float]:
    env = SimpsonBandit(seed=0)
    wrong = CausalGraph(directed_edges=[("A", "Y")])
    true_values = {a: env.true_action_value(a) for a in range(env.n_actions)}
    best_value = max(true_values.values())

    def regret(action: int) -> float:
        return best_value - true_values[action]

    gaps: list[float] = []
    causal_regrets: list[float] = []
    wrong_regrets: list[float] = []
    causal_won = 0
    for seed in range(n_seeds):
        data = _randomized_log(env, n, seed) if randomized else env.sample(n, seed=seed)
        causal_action = ModelBasedAgent(2, graph=env.graph, seed=seed).fit(data).act({"Z": 0})
        wrong_data = {"A": data["A"], "Y": data["Y"]}
        wrong_action = ModelBasedAgent(2, graph=wrong, seed=seed).fit(wrong_data).act({})
        causal_regret = regret(causal_action)
        wrong_regret = regret(wrong_action)
        causal_regrets.append(causal_regret)
        wrong_regrets.append(wrong_regret)
        gaps.append(wrong_regret - causal_regret)
        if causal_regret < wrong_regret:
            causal_won += 1

    array = np.asarray(gaps, dtype=float)
    half_width = 1.96 * array.std(ddof=1) / np.sqrt(array.size) if array.size > 1 else 0.0
    ci_low, ci_high = float(array.mean() - half_width), float(array.mean() + half_width)
    return {
        "causal_regret": float(np.mean(causal_regrets)),
        "wrong_structure_regret": float(np.mean(wrong_regrets)),
        "gap_mean": float(array.mean()),
        "gap_ci_low": ci_low,
        "gap_ci_high": ci_high,
        "n_seeds_causal_won": causal_won,
        "passed": bool(ci_low > 0.0 and causal_won == n_seeds),
    }


if __name__ == "__main__":
    n_seeds = 10
    for label, randomized in (("confounded", False), ("randomized (control)", True)):
        result = run_structure_gate(n_seeds=n_seeds, randomized=randomized)
        print(
            f"{label:<21} causal={result['causal_regret']:.4f}  "
            f"wrong_structure={result['wrong_structure_regret']:.4f}  "
            f"gap={result['gap_mean']:+.4f} "
            f"95% CI [{result['gap_ci_low']:+.4f}, {result['gap_ci_high']:+.4f}]  "
            f"seeds_won={result['n_seeds_causal_won']}/{n_seeds}  "
            f"passed={result['passed']}"
        )

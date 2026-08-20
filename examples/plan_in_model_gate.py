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


def _investment_data(n: int, seed: int) -> dict[str, np.ndarray]:
    """A=1 costs 0.1 at S=0 and pays 1.0 per step once S=1; S_next = A.

    Myopia is provably wrong here: at S=0 the immediate comparison is 0.0 vs -0.1, so a one-step
    planner never buys the state that pays.
    """
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    y = np.where((s == 1) & (a == 1), 1.0, np.where((s == 0) & (a == 1), -0.1, 0.0))
    return {
        "S": s.astype(float),
        "A": a,
        "S_next": a.astype(float),
        "Y": y + rng.normal(0.0, 0.01, size=n),
    }


def _true_return(actions: list[int]) -> float:
    """Score an action sequence in the TRUE investment world, starting at S=0."""
    state, total = 0.0, 0.0
    for action in actions:
        if state == 1.0 and action == 1:
            total += 1.0
        elif state == 0.0 and action == 1:
            total -= 0.1
        state = float(action)
    return total


def run_lookahead_gate(n: int = 20_000, horizon: int = 3) -> dict[str, float]:
    graph = CausalGraph(directed_edges=[("S", "S_next"), ("A", "S_next"), ("S", "Y"), ("A", "Y")])
    data = _investment_data(n, seed=0)

    def rollout(plan_horizon: int) -> float:
        agent = ModelBasedAgent(
            2,
            graph=graph,
            plan_horizon=plan_horizon,
            state=["S"],
            next_state=["S_next"],
            n_rollouts=256,
            seed=0,
        ).fit(data)
        state, actions = 0.0, []
        for _ in range(horizon):
            action = agent.act({"S": state})
            actions.append(action)
            state = float(action)
        return _true_return(actions)

    myopic, lookahead = rollout(1), rollout(horizon)
    return {
        "myopic_return": myopic,
        "lookahead_return": lookahead,
        "passed": bool(lookahead > myopic),
    }


def _no_delay_data(n: int, seed: int) -> dict[str, np.ndarray]:
    """Same per-step reward as the investment world, but S_next carries no trace of A.

    A=1 still costs 0.1 at S=0 and pays 1.0 per step at S=1, but S_next here is an independent
    coin flip -- drawn without looking at S or A -- so nothing the agent does now can change what
    state it is offered next. This is the myopia-neutral control for `run_lookahead_gate`'s
    delayed-reward claim: with no delayed consequence to plan for, a correctly-functioning
    planner should find that horizon-H lookahead buys nothing over the immediate-reward-
    maximizing (myopic) policy.
    """
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=n)
    a = rng.integers(0, 2, size=n)
    s_next = rng.integers(0, 2, size=n)  # independent of both s and a: no delayed consequence
    y = np.where((s == 1) & (a == 1), 1.0, np.where((s == 0) & (a == 1), -0.1, 0.0))
    return {
        "S": s.astype(float),
        "A": a,
        "S_next": s_next.astype(float),
        "Y": y + rng.normal(0.0, 0.01, size=n),
    }


def _no_delay_true_return(states: list[float], actions: list[int]) -> float:
    """Score a (state, action) trajectory in the TRUE no-delay-consequence world.

    Unlike `_true_return`, state here is not derivable from the actions played -- it is an
    exogenous coin flip nobody's action can influence -- so this is handed the actual encountered
    states rather than recomputing them.
    """
    total = 0.0
    for state, action in zip(states, actions, strict=True):
        if state == 1.0 and action == 1:
            total += 1.0
        elif state == 0.0 and action == 1:
            total -= 0.1
    return total


def run_myopia_neutral_gate(n: int = 20_000, horizon: int = 3) -> dict[str, float]:
    """Myopia-neutral control: same reward shape as `run_lookahead_gate`, no delayed consequence.

    ``run_lookahead_gate``'s world is built so myopia is provably wrong, so lookahead winning
    there mostly confirms the rollout machinery runs -- it doesn't show lookahead wins *because
    there is something to look ahead to*. Here ``S_next`` carries no trace of ``A`` (see
    ``_no_delay_data``): the action cannot change future reward, so there is nothing beyond the
    immediate reward for a rollout to discover. Both agents plan against the exact same realized
    state sequence (the exogenous env RNG is reseeded identically on every ``rollout`` call), so
    any gap between them is attributable to the planner, not to luck of the draw.
    """
    graph = CausalGraph(directed_edges=[("S", "S_next"), ("A", "S_next"), ("S", "Y"), ("A", "Y")])
    data = _no_delay_data(n, seed=0)

    def rollout(plan_horizon: int) -> float:
        agent = ModelBasedAgent(
            2,
            graph=graph,
            plan_horizon=plan_horizon,
            state=["S"],
            next_state=["S_next"],
            n_rollouts=256,
            seed=0,
        ).fit(data)
        env = np.random.default_rng(1)  # the TRUE world: an exogenous coin flip, unmoved by A
        state = float(env.integers(0, 2))
        states: list[float] = []
        actions: list[int] = []
        for _ in range(horizon):
            action = agent.act({"S": state})
            states.append(state)
            actions.append(action)
            state = float(env.integers(0, 2))
        return _no_delay_true_return(states, actions)

    myopic, lookahead = rollout(1), rollout(horizon)
    return {
        "myopic_return": myopic,
        "lookahead_return": lookahead,
        "passed": bool(lookahead > myopic),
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

    look = run_lookahead_gate()
    print(
        f"myopic={look['myopic_return']:+.3f}  lookahead={look['lookahead_return']:+.3f}  "
        f"passed={look['passed']}"
    )

    neutral = run_myopia_neutral_gate()
    print(
        f"[control] myopic={neutral['myopic_return']:+.3f}  "
        f"lookahead={neutral['lookahead_return']:+.3f}  "
        f"lookahead_beat_myopic={neutral['passed']}"
    )

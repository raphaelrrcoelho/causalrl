# Causal MBRL Agent — M1a (discovery) Implementation Plan

> Sub-skill: execute task-by-task, TDD, commit per task. Verified via CI (local `/mnt/c` too slow).

**Goal:** Close the "agent *learns* the structure" gap on the bandit: instead of being handed the
graph (M0), the agent runs **interventional causal discovery**, extracts the back-door adjustment
set, adjusts, and still recovers the interventional optimum — with a second verdict on whether
discovery recovered the correct adjustment set.

**Why interventional (not observational):** the Simpson triangle Z→A, Z→Y, A→Y has no unshielded
collider, so observational PC (`discover`) cannot orient it. Under `do(A)`, Y shifts (A→Y); under
`do(Z)`, A and Y shift (Z→A, Z→Y). `discover_interventional` orients all three by the invariance
principle, yielding `backdoor_adjustment_set = {Z}`.

**Scope (M1a only):** the bandit. The sequential DTR/medicine instance and the
distractor-covariate correctness test are M1b (separate plan).

## Global Constraints
- Python ≥3.11; `pytest`; general-use naming; dogfood `discover_interventional` /
  `backdoor_adjustment_set`; CI is the verifier; the M1 verdict is read, not asserted.

## File Structure
- Modify `src/causalrl/envs/suite/simpson_bandit.py` — add `sample_do`.
- Modify `src/causalrl/agents/mbrl.py` — extract `_backdoor_value` helper; add `DiscoveryBackdoorAgent`.
- Modify `src/causalrl/eval/mbrl_probe.py` — add `run_m1_discovery_gate`.
- Modify `src/causalrl/__init__.py` — export `DiscoveryBackdoorAgent`, `run_m1_discovery_gate`.
- Tests: extend `test_simpson_bandit.py`, `test_mbrl_agents.py`, `test_mbrl_probe.py`.

## Task 1: Interventional sampling
- `SimpsonBandit.sample_do(do: Mapping[str, int], n: int, *, seed=None) -> dict[str, np.ndarray]`:
  mutilate — `Z = do["Z"]` if given else Bernoulli(0.5); `A = do["A"]` if given else behavior(Z);
  `Y ~ P_REWARD[A, Z]`.
- Test: `sample_do({"A": 1}, ...)` has all A==1 and Y shifted vs `sample_do({"A": 0})`;
  `sample_do({"Z": 1}, ...)` has all Z==1.

## Task 2: DiscoveryBackdoorAgent
- Extract module fn `_backdoor_value(action, data, treatment, outcome, adjustment) -> float` from
  `BackdoorAdjustedAgent._adjusted_value`; have `BackdoorAdjustedAgent` call it (no behavior change).
- `DiscoveryBackdoorAgent(n_actions, *, variables, treatment="A", outcome="Y")` with
  `discover_and_fit(observational, interventions)`:
  `cpdag = discover_interventional(observational, interventions, variables)`;
  `graph = cpdag.to_causal_graph()`;
  `self.adjustment = tuple(sorted(backdoor_adjustment_set(graph, treatment, outcome)))`;
  values via `_backdoor_value`; `act` returns argmax.
- Test: on Simpson obs + `do(A)` + `do(Z)` samples, `agent.adjustment == ("Z",)` and
  `agent.act(...) == 1` (recovers the optimum by discovering the structure).

## Task 3: M1 discovery gate + exports + verify
- `run_m1_discovery_gate(*, seeds, n) -> dict[str, BenchmarkEstimate]` with keys `discovery`,
  `naive`, `optimal` (discovery agent value from a discover_interventional fit vs naive-marginal).
- Export `DiscoveryBackdoorAgent`, `run_m1_discovery_gate` in `_EXPORTS` + `__all__`.
- Push; CI green; run `run_m1_discovery_gate`; record verdict in `PROGRESS.md`.
  GO iff `discovery.mean > naive.mean` and the recovered adjustment set is `{Z}`.

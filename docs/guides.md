# Task Guides

Eight runnable, end-to-end walkthroughs of the core workflows — five that score a policy, one that
trains an agent online, one that decides a continuous action under a budget, and one that learns
the environment's dynamics graph and feeds it into training. Each is a self-contained script under `examples/guides/` that is executed in CI, so the
code here always works. Run any of them with `python examples/guides/<name>.py`. Guides 1-5 and 8 run
on the numpy core; guides 6 and 7 fit SCMs and need the `causalrl[torch]` extra.

## 1. Evaluate a policy offline under confounding

`examples/guides/01_evaluate_offline_under_confounding.py`

You have logged `(state, action, reward)` data and a candidate policy. `certify_policy` bounds the
policy's value improvement over the behaviour policy under a marginal-sensitivity budget and reports
the **tipping `gamma`** — the confounding strength at which the "ship it" decision would flip.

```python
from causalrl import certify_policy

cert = certify_policy(dataset, target_actions, gamma_max=5.0)
print(cert.decision, cert.certified, cert.tipping_gamma)
```

## 2. Bound an effect under `gamma` with estimated propensities

`examples/guides/02_bound_under_gamma_estimated_propensities.py`

With only an *estimated* propensity model, `ipw_sensitivity_bounds` returns a `BOUNDED` certificate
at each `gamma`; the interval widens monotonically and `tipping_gamma` finds where it first crosses a
reference.

```python
from causalrl import ipw_sensitivity_bounds

cert = ipw_sensitivity_bounds(outcomes, estimated_propensities, gamma=2.0)  # BOUNDED
lo, hi = cert.value.lower, cert.value.upper
```

## 3. Transport across regimes, including a mechanism swap

`examples/guides/03_transport_across_regimes.py`

A posterior over environment parameters becomes a cloud of calibrated `Regime`s (a `Regime` can mark
a mechanism swap via a selection node); `across_regimes` reports the `[min, max]` envelope of a
functional over the ensemble.

```python
from causalrl import regimes_from_posterior, across_regimes

regimes = regimes_from_posterior(posterior, selection=["reward_mechanism"])
envelope = across_regimes(regimes, transported_value)   # worst-case across calibrated configs
```

## 4. Certify an agent inside a population

`examples/guides/04_certify_agent_in_population.py`

`linear_gaussian_population_env` exposes one ego agent in a fixed population as a per-agent causal
environment; a doubly-robust `certify_effect` recovers the ego's action effect and matches the
interventional ground truth from `env.do(...)`.

```python
from causalrl import certify_effect, linear_gaussian_population_env

env = linear_gaussian_population_env(ego="ego", ego_effect=1.5)
cert = certify_effect(graph, "ego", "Y", data, method="aipw")
```

For the *learning* side of a population, `run_no_regret` plays the game with one no-regret learner
per free agent and hands the realized empirical joint to the certificate layer:

```python
from causalrl import certify_cce_do, run_no_regret

run = run_no_regret(population, 20_000, do={"A2": 0})
cert = certify_cce_do(game, welfare, do={"A2": 0}, no_regret=False, epsilon=run.regret)
```

## 5. Scale it

`examples/guides/05_scale_it.py`

The same importance-sampling certificate runs over a log far larger than memory: `stream_policy_value`
consumes a `TrajectoryLog` one batch at a time and never materialises it. Swap the in-memory log for a
Parquet path (`log.to_parquet(path)` then `stream_policy_value(path)`) and it streams row-groups from
disk unchanged.

```python
from causalrl.ope.ipw import stream_policy_value

cert = stream_policy_value(log, weight="weight", reward="reward", batch_size=100_000)
```

## 6. Train an agent that learns its causal model while acting

`examples/guides/06_learn_the_scm_while_acting.py`

The only guide that *trains* something. `OnlineCausalMBRL` holds an interventional Markov
equivalence class (I-MEC) — one fitted SCM per DAG still consistent with the data — refits it from
its own experiments, and plans inside it. On a world where the observational contrast reverses the
causal one, the log alone leaves six DAGs standing and five of them deploy the wrong action; the
first randomized `do(A)` collapses the belief to one member and **regret goes to zero**. The loop
branches on `structure_uncertain()`: probe for an experiment while the structure is undetermined,
act once it is not.

```python
from causalrl import OnlineCausalMBRL

agent = OnlineCausalMBRL(("Z", "A", "Y"), treatment="A", outcome="Y", actions=(0.0, 1.0))
agent.ingest(offline_log)                        # off-policy rows it starts from
agent.refit()                                    # -> the I-MEC belief
target = agent.probe() if agent.structure_uncertain() else None   # what to experiment on
agent.observe(row, intervention={"A": a})        # one transition of its own experiment
agent.refit()
agent.act()                                      # Thompson sampling over structure
```

`probe()` here names `Z`, the confounder — the most informative experiment is one this agent cannot
run, because nothing it controls sets `Z`. The guide prints that rather than hiding it.

## 7. Decide a continuous action under a wall-clock budget

`examples/guides/07_decide_a_continuous_dose_on_a_budget.py`

The action is a real number, not an arm. `certify_fitted_query` first checks that the fitted model
describes the regime being asked about; `AnytimeInterventionSearch` then searches the `Continuous`
domain, keeping a usable incumbent at every instant and returning it when the `Deadline` expires;
and the certificate states whether the search was complete or cut off by its clock.

```python
from causalrl import Continuous, Deadline, InterventionSpace, certify_fitted_query, fit_scm
from causalrl.agents.anytime import AnytimeInterventionSearch
```

## 8. Learn the dynamics graph, train on what matters, augment the rest

`examples/guides/08_learn_the_dynamics_and_augment.py`

`DistractorReachEnv` has seven state coordinates and a reward that reads one. From 300 logged steps
of a policy that mostly stands still, `learn_dynamics_graph` recovers the one-step graph
`(s_t, a_t) -> (s_{t+1}, r_t)`; `partition_state` reads off the **action-sufficient state**
`(x, wind)`; and `counterfactual_actions` replays every logged step under the actions not taken,
with its own abducted noise, through a model fitted on that graph. Fitted Q-iteration trained on
the reduced, augmented data beats the full-state learner by a wide margin, and is untouched when the
`shadow` coordinate it never reads changes mechanism at deployment.

The edge tests check each output for serially correlated noise and correct for it. If
`graph.dependent_noise` is not empty, the state may be missing a slow influence, or `test` may be too
rigid for the mechanism. To see which mechanisms changed in a new environment, pass both logs and the
graph to `localize_dynamics_shift`.

The guide's negative is the point: the same augmentation through a graph missing the true edge
`a -> x'` passes the fitted-model fidelity gate (that mechanism still fits well) and produces the
worst policy of the four. Counterfactual augmentation is exactly as good as the graph.

```python
from causalrl import (
    CausalStateAbstraction, collect_transitions, counterfactual_actions,
    fit_dynamics_model, learn_dynamics_graph, partition_state,
)

logs = collect_transitions(env, 300, state_names=env.state_names)
graph = learn_dynamics_graph(logs)                     # one CI test per candidate edge
keep = partition_state(graph).indices                  # the action-sufficient coordinates
small_env = CausalStateAbstraction(env, keep)          # train any Gymnasium learner on this
extra = counterfactual_actions(logs, fit_dynamics_model(logs, graph))   # refuses on a poor fit
```

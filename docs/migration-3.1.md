# Migrating to causalrl 3.1

3.1 breaks nothing. Code written for 3.0 runs unchanged; where a name or module moved, the old path
still works and emits a `DeprecationWarning` that names the new one. Every old path is removed in
4.0. Run your tests with `-W error::DeprecationWarning` to find what to update.

**Imports from `causalrl` itself did not move.** `from causalrl import X` is the stable surface;
everything on this page concerns deeper module paths.

## Modules that moved

Each old module is an alias of the new one: the same module object, so private helpers and
`monkeypatch` targets keep working until 4.0.

| Old module | New module |
| --- | --- |
| `causalrl.identification.transport` | `causalrl.transport.formula` |
| `causalrl.identification.transport_regret` | `causalrl.transport.regret` |
| `causalrl.identification.bounds` | `causalrl.bounds.partial` |
| `causalrl.identification.counterfactual_bounds` | `causalrl.bounds.counterfactual` |
| `causalrl.identification.decision` | `causalrl.bounds.decision` |
| `causalrl.identification.estimate` | `causalrl.bounds.decision` |
| `causalrl.scm.graph` | `causalrl.graphs.causal_graph` |
| `causalrl.games` | `causalrl.magames.game` |
| `causalrl.agents.no_regret` | `causalrl.magames.no_regret` |
| `causalrl.agents.primitives` | `causalrl.ope.bounds` |
| `causalrl.agents.factored_advantage` | `causalrl.agents.cgfa.advantage` |
| `causalrl.agents.cgfa_critic` | `causalrl.agents.cgfa.critic` |
| `causalrl.ope.sequential` | `causalrl.ope.longitudinal` |
| `causalrl.ope.sequential_test` | `causalrl.ope.confidence_sequence` |
| `causalrl.backends.streaming` | `causalrl.data.streaming` |
| `causalrl.interop.columnar_sim` | `causalrl.envs.columnar` |
| `causalrl.protocols` | `causalrl.envs.protocols` |
| `causalrl.scale.d3rlpy` | `causalrl.interop.d3rlpy` |

The `causalrl.scale` package itself warns on import; `certify_policy` is `causalrl.certify_policy`.

## Modules that were split

These modules still exist, but some of their names now live elsewhere. Importing a moved name from
the old module warns and returns the same object. (`Estimand` now lives in
`causalrl.identification.estimand` and is still importable from `id_algorithm` without a warning.)

| Old module | Names | New module |
| --- | --- | --- |
| `causalrl.identification.id_algorithm` | `estimate_effect`, `estimate_effect_with_experiments` | `causalrl.estimate.discrete` |
| | `Domain`, `identify_transport`, `is_transportable_effect`, `identify_transport_general`, `is_transportable_general` | `causalrl.transport.identify` |
| | `estimate_transported_effect`, `estimate_transport_general` | `causalrl.transport.estimate` |
| `causalrl.imitation` | `is_imitable`, `imitation_backdoor_set` | `causalrl.identification.imitation` |
| | `BehavioralCloning`, `CausalImitator` | `causalrl.agents.imitation` |
| `causalrl.agents.mbrl` | `BackdoorAdjustedAgent`, `TransportBackdoorAgent`, `DiscoveryBackdoorAgent`, `FunctionApproxBackdoorAgent`, `GFormulaBackdoorAgent` | `causalrl.agents.backdoor` |
| | `CertifiedPolicyAgent` | `causalrl.agents.certified` |

## Names that were renamed or merged

| Old | New |
| --- | --- |
| `is_identifiable_effect(g, X, Y)` | `is_identifiable(g, X, Y)` |
| `is_gid_identifiable(g, X, Y, experiments)` | `is_identifiable(g, X, Y, experiments=experiments)` |
| `PayoffError` | `PayoffUncertainty` (`causalrl.magames.cce`): a bound, not an exception |
| `causalrl.state.TransitionBatch` | `FactoredTransitions` (`causalrl.data`), which `unpack_transitions` now returns |
| `causalrl.run_m0_kill_gate` and the other `run_m*` | `causalrl.eval.mbrl_probe` |

`is_identifiable` takes a single name or a collection for the treatment and the outcome. The
transport functions take either a `SelectionDiagram` or a graph plus `selection=`.

## Behaviour you may notice

- **Discrete routines raise `ValueError` on a continuous column** instead of truncating it: structure
  discovery, `estimate_effect` and the transport estimators, `localize_mechanism_shift`, and the
  imitation agents. If yours starts raising, its earlier answer came from the truncated data. Encode
  or bin the column, or pass `method="regression"` to `localize_mechanism_shift`. A float column of
  exact integers still passes; one with float noise (`2.9999999`) needs an explicit `np.rint`.
- **The tabular back-door agents raise on a continuous adjustment column** that leaves no two actions
  in the same stratum; every action used to get the same value. Bin it, or pass
  `continuous_confounder=True` to `CausalMBRLAgent`.
- **`learn_dynamics_graph` can return fewer edges.** Outputs whose residuals are serially correlated
  are tested with a robust variance and named in `dependent_noise`. `noise="independent"` restores
  the previous linear and quadratic tests exactly. `test="gcm"` changes on every log: its penalty and
  folds are chosen differently.
- **Batch agents' `fit` returns the agent**, so `agent = Agent(...).fit(data)` works everywhere.
  Code that ignored the return value is unaffected.
- **The Beta–Bernoulli agents reject rewards outside `[0, 1]`** instead of updating a posterior
  that no longer means anything. Rewards inside the interval may be fractional.
- **Ties in a greedy choice go to the lowest action index** in every tabular agent; a `NaN` value
  raises instead of being picked or skipped.
- **The numpy environments draw from `self.np_random`**, Gymnasium's own generator, so
  `env.reset(seed=s)` fixes the whole run the way Gymnasium documents. The streams are identical
  to the previous `default_rng(seed)` draws.
- **Torch-backed code no longer reseeds torch's global generator.** A seed passed to the library
  fixes the library's draws without changing yours.
- **`ConfoundedMDP` is a `gymnasium.Env` but no longer a `CausalEnv`**; it never had the
  `CausalEnv` contract. Its `scm` attribute is `None` unless one is attached.
- **Every confounded environment reports `info["confounders"]`** on reset and on each step, next to
  its older keys, and eight more environments are registered with Gymnasium (`MABUC-v0`,
  `DTR-v0`, `SequentialDTR-v0`, `SequentialMABUC-v0`, `ConfoundedGridworld-v0`,
  `ConfoundedContextualBandit-v0`, `CounterfactualBandit-v0`, `DistractorReach-v0`).

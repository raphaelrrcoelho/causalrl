# Roadmap

`causalrl` follows [semantic versioning](https://semver.org). This roadmap states intentions, not
promises; the library's honesty-about-scope rule applies here too. Developer notes behind each item
live in [`docs/dev/`](docs/dev/README.md).

## Where 3.0 left the library

3.0 recentred the library on reinforcement learning: `act()` returns a policy, the off-policy
evaluation surface lives in `causalrl.ope`, and `certify_policy` gates a learned policy on whether
its improvement survives hidden confounding. The coverage follows Bareinboim's 9-task taxonomy.

Two gaps remained. **Coverage:** the factored-MDP line of causal RL -- learning the causal graph of
the *dynamics*, abstracting the state down to what matters, generating counterfactual experience,
adapting only the mechanisms that changed (Lu, Huang, Zhang, Schölkopf and co-authors) -- had no
home. **Usage:** most of the surface either plans inside a model the library owns or certifies a
policy trained elsewhere; little of it plugs *into* the training loop of an existing RL stack.

## 3.1 (released 2026-12-24)

- **One home per concept.** `transport/`, `bounds/` and `graphs/` hold their code instead of
  re-exporting it from `identification/` and `scm/`; `discovery` is a package split by algorithm.
  Every old path is a deprecated alias until 4.0.
- **`causalrl.dynamics`** -- learn the dynamics graph `(s_t, a_t) -> (s_{t+1}, r_t)` from logged
  transitions with conditional-independence tests; partition the state into
  controllable / reward-relevant parts; reduce a Gymnasium observation to the action-sufficient
  coordinates; fit an additive-noise dynamics model on the learned graph. The edge tests hold their
  level when the noise is serially correlated, and say which outputs it was found in.
- **Shift localisation for continuous data.** `localize_dynamics_shift` tests which mechanisms of a
  learned dynamics graph differ between two logs; `localize_mechanism_shift(method="regression")`
  does it for columns on a causal graph. The discrete routines refuse a continuous column instead of
  truncating it.
- **`causalrl.augment`** -- counterfactual data augmentation for any off-policy learner: CoDA-style
  swaps of independent sub-processes and SCM-abduction counterfactuals for unlogged actions, with
  an adapter into Stable-Baselines3 replay buffers (d3rlpy's episode-structured dataset is
  deliberately not a target).
- **Sibling interfaces agree.** One identifiability predicate (`is_identifiable`, names or sets,
  with or without experiments); transport functions take a `SelectionDiagram`; every batch agent's
  `fit` returns `self`; the tabular agents share one Beta posterior, one UCB1 table and one greedy
  tie-break; every confounded environment reports `info["confounders"]` and is registered with
  Gymnasium.
- **One transition type.** `FactoredTransitions` (`causalrl.data`) converts losslessly to and from
  `ConfoundedTrajectoryDataset`, `TrajectoryLog` and lists of `FeatureTransition`, records
  truncation apart from termination, and numbers episodes; every rollout runs one step loop.
- **Array-native agents, first half.** `Agent[ObsT, ActT]` is generic (a bare `Agent` is still
  `Agent[dict[str, Any], int]`), and `VectorEncoder` runs the fitted backups on vector
  observations.

## Next

- **Few-shot transfer (AdaRL-style).** `localize_dynamics_shift` says *which* mechanisms of a
  learned dynamics model shifted; refit only those from a handful of target transitions, keep the
  rest, and re-plan. Two things to settle first, both measured while building it: with 30 target
  steps it finds a halved action effect only about 60% of the time, so the refit must cope with a
  missed shift; and a hidden slow influence plus a new policy is reported as a shift that is not
  there.
- **Deconfounding world model** (Lu, Schölkopf & Hernández-Lobato 2018). A sequential latent-variable
  model with a latent confounder of observation, action and reward, and `do(a)` rollouts that
  integrate it out; torch, behind the `[torch]` extra.
- **`Box` actions.** `Agent` is generic in its action type, but every shipped agent still picks a
  discrete action; a continuous-action agent family is a separate line of work, not a type change.

## Later

- Invariant causal representations for imitation and RL across environments.
- Counterfactual credit assignment over the learned dynamics graph.
- Community-requested taxonomy slices and benchmarks.

## 4.0

Remove everything 3.1 deprecated: the moved-module aliases listed in
[the 3.1 migration note](docs/migration-3.1.md), the names split out of `id_algorithm`, `imitation`
and `agents.mbrl`, the `causalrl.scale` package, `is_identifiable_effect` /
`is_gid_identifiable`, `TransitionBatch`, `PayoffError`, and the `run_m*` top-level names.

Contributions are welcome -- see [CONTRIBUTING.md](CONTRIBUTING.md) and the `good first issue` label.

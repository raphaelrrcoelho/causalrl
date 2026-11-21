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

## 3.1 (in progress)

- **One home per concept.** `transport/`, `bounds/` and `graphs/` hold their code instead of
  re-exporting it from `identification/` and `scm/`; `discovery` is a package split by algorithm.
  Every old path is a deprecated alias until 4.0.
- **`causalrl.dynamics`** -- learn the dynamics graph `(s_t, a_t) -> (s_{t+1}, r_t)` from logged
  transitions with conditional-independence tests; partition the state into
  controllable / reward-relevant parts; reduce a Gymnasium observation to the action-sufficient
  coordinates; fit an additive-noise dynamics model on the learned graph.
- **`causalrl.augment`** -- counterfactual data augmentation for any off-policy learner: CoDA-style
  swaps of independent sub-processes and SCM-abduction counterfactuals for unlogged actions, with
  adapters into d3rlpy datasets and Stable-Baselines3 replay buffers.

## Next

- **Few-shot transfer (AdaRL-style).** `localize_mechanism_shift` already says *which* mechanisms
  shifted between domains; refit only those from a handful of target transitions and re-plan.
- **Deconfounding world model** (Lu, Schölkopf & Hernández-Lobato 2018). A sequential latent-variable
  model with a latent confounder of observation, action and reward, and `do(a)` rollouts that
  integrate it out; torch, behind the `[torch]` extra.
- **Array-native agent interface.** `Agent.act(observation: dict) -> int` assumes a discrete action
  and a dict observation; Gymnasium-native agents need vector observations and `Box` actions.
- **One transition type.** `ConfoundedTrajectoryDataset` (tabular), `TrajectoryLog` (columnar) and
  `FactoredTransitions` (vector) should convert losslessly into each other.

## Later

- Invariant causal representations for imitation and RL across environments.
- Counterfactual credit assignment over the learned dynamics graph.
- Community-requested taxonomy slices and benchmarks.

## 4.0

Remove the 3.1 deprecated module aliases (`causalrl.identification.{bounds,transport,transport_regret}`,
`causalrl.scm.graph`).

Contributions are welcome -- see [CONTRIBUTING.md](CONTRIBUTING.md) and the `good first issue` label.

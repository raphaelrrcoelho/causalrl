# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **`causalrl.dynamics`** — the causal graph of a factored MDP's one-step dynamics, and what it
  tells a policy. It reads `FactoredTransitions` (see below), collected from any Gymnasium env
  with a vector observation by `collect_transitions(env, n)`.
  `learn_dynamics_graph` recovers `(s_t, a_t) -> (s_{t+1}, r_t)` with one conditional-independence
  test per candidate edge, conditioning on every other input (no search: without instantaneous
  effects that is what identifies the parents). Three numpy-only tests — `"linear"`, `"quadratic"`
  (default; both models expanded to second order so a curved mechanism does not leak into a false
  edge) and `"gcm"` (Shah & Peters' generalised covariance measure on multi-scale random Fourier
  features) — Bonferroni-corrected by default, with `known` / `forbidden` background knowledge and
  every edge's p-value on the result. `partition_state` sorts coordinates into controllable ×
  reward-relevant classes; the reward-relevant closure is the action-sufficient state (a
  model-irrelevance abstraction: same optimal policy, same `Q*`), and `CausalStateAbstraction`
  wraps a Gymnasium env down to it so any RL library trains on the reduced observation.
  `fit_dynamics_model` fits an additive-noise mechanism per output on the graph (ridge, or random
  Fourier features) with abduction, counterfactuals, bootstrap-noise rollouts and a cross-fitted
  held-out `R^2` per mechanism.
- **`causalrl.augment`** — counterfactual data augmentation for off-policy learners.
  `coda_augment` (CoDA, Pitis et al. 2020) recombines causally independent sub-processes of two
  logged transitions, fitting nothing; the reward travels with its own component unless a
  `reward_fn` relabels it. `counterfactual_actions` (Lu et al. 2020) replays each logged step under
  the actions not taken with its own abducted noise; outputs the action does not reach are replayed
  exactly, and the call raises `LowFidelityError` when a mechanism it must imagine through has a
  held-out `R^2` below `min_r2`. `add_to_replay_buffer` (Stable-Baselines3-style, duck-typed) and
  `to_arrays` hand the result to an existing training loop. d3rlpy is deliberately not a target:
  its episode-structured dataset would turn independent transitions into spurious self-transitions.
- **`DistractorReachEnv`** — a factored-state control task with one coordinate of every causal
  kind (controllable/relevant, wind, a controllable-but-irrelevant lamp, a `shadow` correlate of the
  reward that is a child of position, noise) and its `true_graph()`; `clip=True` makes the position
  mechanism one a low-order regression misfits.
- **Task guide 8** (`examples/guides/08_learn_the_dynamics_and_augment.py`): from 300 logged steps,
  learn the graph, reduce the state, augment with counterfactual actions, and train fitted
  Q-iteration four ways. The negative is recorded: augmentation through a graph missing the true
  `a -> x'` edge passes the fidelity gate and yields the worst policy of the four.
- **`EmpiricalGame` + `PayoffUncertainty`** (`causalrl.magames`, exported top-level) — the finite game
  whose payoff table was *measured* rather than given, and the error that comes with it.
  `EmpiricalGame.from_samples(strategies, samples)` averages a complete round-robin over a strategy
  pool (the standard empirical-game-theoretic construction), keeping each cell's standard error and
  replication count; `.to_game()` materialises the normal form over integer actions in the pool's
  own order, so `run_no_regret` / `cce_regret` / `certify_cce_do` apply unchanged and a marginal
  reads back by strategy name. `.payoff_error(alpha=..., functional_terms=...)` turns those standard
  errors into the cellwise bound the certificate layer accepts (a normal interval Bonferroni-
  corrected over every cell, so it holds simultaneously — which is what the LPs need).
- **`certify_cce_do(..., payoff_error=...)`** — the seam that stops a measured table being certified
  as if it were the game. A deviation gain is a difference of two estimated cells, so the polytope
  is relaxed by `2 * utility` (the same slot a measured regret occupies, for the same reason) and
  the resulting bounds are widened by the functional's own error. `value` still reports the
  partial-identification region of the table as handed over; the new `ci` reports what also survives
  the measurement, at the recorded `alpha`; vacuity is judged on `ci`; and `IDENTIFIED` is withheld
  with a `Hedge` saying why — a functional constant over an *estimated* polytope is constant in the
  estimate, which is not the same claim. Recorded as a checkable `Assumption("payoff-estimate")`.
  Omitting the argument leaves existing certificates untouched.
- **`NoRegretRun.marginal(agent)` / `NoRegretRun.boundary_mass(agent)`** — two more reads of the
  realized joint the run already carries, beside `empirical_joint` and `regret`. `marginal` is what
  one agent played; `boundary_mass` is the mass on the extreme actions of an ordered action grid,
  the diagnostic for an equilibrium that is capped by where the grid was stopped rather than settled
  where the game puts it.
- **`examples/empirical_game_pool.py`** — the measured case end to end: a thin round-robin abstains
  where a thick one certifies, and a truncated action grid is caught by its own boundary mass.

- **`localize_dynamics_shift`** (`causalrl.dynamics`, exported top-level) -- which of an
  environment's mechanisms differ between two or more logs of transitions, tested on a
  `DynamicsGraph`: every next-state coordinate and the reward, each for a moved regression and for a
  changed noise level (`mean_p_value` / `spread_p_value` on the report). Only mechanisms are tested,
  so logs from two policies in one environment report no shift. The negative is recorded: when a slow
  influence is missing from the state *and* the policies differ, an unchanged mechanism does look
  shifted; the report marks those nodes `dependent_noise`.
- **`localize_mechanism_shift(..., method="regression")`** -- the same test for continuous columns on
  a `CausalGraph`. `ShiftReport.selection` feeds `identify_transport` as before.

- **`FactoredTransitions` is the one columnar transition type** (`causalrl.data`). Named
  state/action coordinates, discrete or continuous actions, and now a `truncated` column kept
  apart from `dones` (a time limit is not an absorbing state: `not_done` is `0` only at a
  terminal row) and `episode_ids`, derived from the two flags when not given; `concat` numbers the
  second log's episodes after the first's. Lossless conversions to and from the tabular
  `ConfoundedTrajectoryDataset` (`from_dataset` / `to_dataset`), lists of `FeatureTransition`
  (`from_feature_transitions` / `to_feature_transitions`) and the long-format `TrajectoryLog`
  (`TrajectoryLog.from_transitions` / `.to_transitions`). `unpack_transitions` returns one, so the
  fitted backups read it too.
- **`causalrl.data.rollout.iter_steps`** -- the one reset/act/step loop. `generate_logs`,
  `collect_transitions` and `run_episodes` all drive it, so they agree on seeding (one seed at the
  first reset fixes the run) and on what ends an episode (`terminated` or `truncated`).
- **`is_identifiable(graph, treatment, outcome, *, experiments=None)`** -- one identifiability
  predicate for the ID and gID algorithms, taking a single name or a collection on either side.
- **`Agent[ObsT, ActT]`** is generic, with defaults (`dict[str, Any]`, `int`), so a bare `Agent`
  annotation and every existing subclass mean what they did; an agent over vector observations
  declares `Agent[NDArray[np.float64], int]`. **`VectorEncoder`** passes a vector observation (or
  one entry of a dict) through as features, so `FittedQIteration` and `BoundedFittedQIteration`
  run on array observations. Tabular agents read the state through one helper, which accepts a
  bare integer observation as well as `{"state": ...}`. `Box` actions remain out of scope.
- **Every confounded environment reports `info["confounders"]`** on reset and on every step (the
  older per-env keys stay). Eight more Gymnasium IDs: `ConfoundedContextualBandit-v0`,
  `CounterfactualBandit-v0`, `MABUC-v0`, `ConfoundedGridworld-v0`, `DTR-v0`,
  `SequentialDTR-v0`, `SequentialMABUC-v0`, `DistractorReach-v0`.
- **Transport functions accept a `SelectionDiagram`** (`causalrl.transport.diagram`) in place of a
  graph plus `selection=`; passing both is a `TypeError`.
- **Lazy subpackage namespaces.** `causalrl.agents`, `.data`, `.envs`, `.eval`,
  `.identification` and `.interop` re-export exactly their public names, generated from the
  top-level table by `tools/sync_exports.py`, and import nothing until a name is used.
- **`docs/migration-3.1.md`** -- every moved, split and renamed path, and the behaviour changes
  below.

### Fixed
- **A continuous column is refused, not truncated, by the discrete routines.**
  `conditional_mutual_information`, `discover`, `discover_latent`, `discover_interventional`,
  `localize_mechanism_shift`, `estimate_effect` (and the gID and transport estimators beside it),
  `transport_gcomp`, `BehavioralCloning` and `CausalImitator` cast to `int`, so a confounder on
  `[0, 0.45]` became a constant and the answer came back confident and wrong: "no shift, p = 1.0"
  for a mechanism whose slope had flipped, no edge between columns correlated at 0.96. They now
  raise `ValueError` naming the column. Integral floats (`0.0`, `1.0`) still pass.
- **The tabular back-door agents refuse a continuous adjustment column** when no two actions share a
  stratum. Every row was a stratum of its own, so all actions got the same value: an effect of 0.3
  came back as a tie and arm 0. `DiscoveryBackdoorAgent` still takes a continuous *outcome*; it no
  longer puts variables later than the treatment into the structure search, where they are not needed.
- **`learn_dynamics_graph` no longer invents edges when the noise is serially correlated.** The
  tests assumed independent rows. With AR(0.8) noise the default test put a false edge in 99% of
  graphs (4 states, 2,000 steps, 150 runs); it now does in 6%, against 4% on independent noise.
  Per-edge false positives are 4-7% across the noise models tried (nominal 5%), except 10% for weak
  correlation, AR(0.3), on 300 rows, which is too faint to detect there. `noise="auto"` checks each
  output's residuals for persistence within episodes and switches to an autocorrelation-robust
  variance where needed; the outputs it switched are listed in `DynamicsGraph.dependent_noise`, a
  sign that the state is missing something slow or that `test` is too rigid. It reads row order, so
  a shuffled log defeats it.
- **`test="gcm"` is close to its level.** A fixed light ridge on 200 features overfitted both
  regressions and rejected 11% of absent edges on clean data. The penalty is now chosen by
  generalised cross-validation, over five folds of contiguous blocks: 6% on 2,000 clean steps, and
  up to 9% on 300 or with strongly correlated noise.
- **A mechanism that fits exactly no longer has its rounding error tested for edges.**

### Changed
- **`learn_dynamics_graph` factorises the design once** instead of refitting two regressions per
  edge. The linear and quadratic statistics are the same to rounding. With 40 coordinates and 5,000
  steps the quadratic test takes about 5 s of CPU for all 1,681 edges; it took about 2 s for each.
- **One home per concept.** The packages that used to re-export code living elsewhere now hold it:
  `causalrl.transport` owns the transportability decision (`transport/formula.py`, was
  `identification/transport.py`) and the transfer-regret certificate (`transport/regret.py`, was
  `identification/transport_regret.py`), and re-exports `localize_mechanism_shift` beside them;
  `causalrl.bounds` owns `Interval` / `manski_bounds` / `tipping_gamma` / the pivotality and
  confounding-bias bounds (`bounds/partial.py`, was `identification/bounds.py`); `causalrl.graphs`
  owns `CausalGraph` (`graphs/causal_graph.py`, was `scm/graph.py`). `identification/` is now only
  identification. Top-level names (`from causalrl import ...`) are unchanged.
- **`causalrl.discovery` is a package**, split by algorithm into `ci`, `classes` (`CPDAG`/`PAG`),
  `pc`, `interventional` and `fci`. `from causalrl.discovery import ...` is unchanged for every
  public name; `discover_latent` joins its `__all__`. Private helpers moved with their algorithm
  (`causalrl.discovery.pc.apply_meek_rules`, `.pc.pc_skeleton`, `.fci._rule1` ...).
- **Developer notes moved to `docs/dev/`** (design docs, plans, progress logs, the architecture
  audit, the equilibrium-counterfactuals paper) and are excluded from the site and the sdist. The two
  user-facing write-ups are now `docs/results/causal-mbrl.md` and `docs/results/real-data.md`, in the
  site navigation under *Results*.
- `ROADMAP.md` rewritten for 3.x.
- **More modules found their home** (old paths are deprecated aliases; the full table is in
  `docs/migration-3.1.md`): counterfactual and decision bounds to `causalrl.bounds`; games and
  no-regret learners to `causalrl.magames`; the OPE primitives to `causalrl.ope.bounds`;
  `ope.sequential` / `ope.sequential_test` to `ope.longitudinal` / `ope.confidence_sequence`;
  streaming to `causalrl.data`; protocols and the columnar simulator to `causalrl.envs`; d3rlpy to
  `causalrl.interop.d3rlpy`; the CGFA modules into `causalrl.agents.cgfa`.
- **Large modules split by responsibility.** `id_algorithm` keeps identification (the estimand
  type, discrete estimators and transport went to `identification.estimand`,
  `estimate.discrete` and `transport.identify` / `.estimate`); `imitation` split into the
  criterion (`identification.imitation`) and the agents (`agents.imitation`); `agents.mbrl` into
  `agents.backdoor` and `agents.certified`; the SCM fitters into the `scm.fitters` package;
  `CPDAG.members()` carries Markov-equivalence enumeration; the tabular MDP solvers into
  `envs.tabular`.
- **Sibling agents share their parts.** One Beta posterior, one UCB1 table and one greedy
  tie-break (lowest index; `NaN` raises) across the tabular agents; one feature-space base for the
  two fitted-Q agents; every batch agent's `fit` returns `self`.
- **The Beta–Bernoulli agents reject rewards outside `[0, 1]`** instead of corrupting the
  posterior; fractional rewards in the interval are accepted.
- **Numpy environments draw from Gymnasium's `self.np_random`**, so `reset(seed=...)` behaves as
  Gymnasium documents. The draws are identical to the previous `default_rng(seed)` streams.
- **Torch code seeds a private CPU generator** instead of `torch.manual_seed`, so a seed given to
  the library no longer resets the caller's global torch state (and no CUDA device is touched).
- **`ConfoundedMDP` is a plain `gymnasium.Env`**, no longer a `CausalEnv` it never honoured; its
  `scm` is `None` unless attached.
- **Exceptions live in `causalrl.exceptions`**; shared statistics helpers in one private module;
  every routine that returns a certificate has its certified form beside its kernel.
- `typing-extensions` is a dependency on Python < 3.13 (TypeVar defaults for the generic `Agent`).
- The dev dependency group is gone (the extras cover it), the internal `_backend` package is
  removed, and the paper sources under `docs/dev/` are no longer tracked.

### Deprecated
- `causalrl.identification.transport`, `causalrl.identification.transport_regret`,
  `causalrl.identification.bounds` and `causalrl.scm.graph` are aliases of their new homes (the
  same module object, so private helpers and `monkeypatch` targets keep working) and emit a
  `DeprecationWarning` on import, attributed to the importing line. They are removed in 4.0.
  **Migration:** `causalrl.identification.transport` -> `causalrl.transport.formula`;
  `causalrl.identification.transport_regret` -> `causalrl.transport.regret`;
  `causalrl.identification.bounds` -> `causalrl.bounds.partial`; `causalrl.scm.graph` ->
  `causalrl.graphs.causal_graph` -- or import the name from `causalrl`, `causalrl.transport`,
  `causalrl.bounds` or `causalrl.graphs`.
- Every other module listed in `docs/migration-3.1.md` is likewise a warning alias until 4.0,
  and the names split out of `identification.id_algorithm`, `causalrl.imitation` and
  `causalrl.agents.mbrl` warn when imported from their old module. The `causalrl.scale` package
  warns on import.
- `is_identifiable_effect` and `is_gid_identifiable` warn and delegate to `is_identifiable`.
- `PayoffError` is `PayoffUncertainty` (a bound on estimation error, not an exception).
- `causalrl.state.TransitionBatch`: `unpack_transitions` returns `FactoredTransitions`.
- `causalrl.run_m0_kill_gate` and the other `run_m*` names: import them from
  `causalrl.eval.mbrl_probe`.

## [3.0.0] - 2026-08-07

### Added
- **`conformal_action_value(dataset, target_actions, *, alpha)`** (`causalrl.conformal`, exported
  top-level) — the off-policy caller of the weighted conformal path, and the RL entry point to
  `conformal/`. The calibration likelihood ratio `dP_test/dP_cal` that `conformal_quantile` already
  accepted *is* the propensity ratio `pi_target(a|s) / pi_behavior(a|s)` for off-policy evaluation;
  this computes it from any `LoggedDecisions` log and the same per-decision
  `target_actions` `certify_policy` takes (`None` scores the logging policy itself). Returns an
  `EMPIRICAL` certificate whose `ci` is a distribution-free band for **the return of one decision**
  under the policy — `value` is `None` and the claim says so; it is not a confidence interval for
  `V(pi) = E[return]`. Each end is a one-sided bound at `alpha/2`; the test point's own ratio is
  bounded by the largest the policy can produce (conservative rather than average); a positivity
  gap gives a vacuous band plus a `Hedge`, and too little effective weight gives an infinite end
  rather than a false finite one. Assumptions recorded: weighted exchangeability, no unmeasured
  confounding, positivity (with the effective sample size and the unsupported actions as
  diagnostics, under the `"unsupported"` detail key).
- **`certify_policy(..., alpha=...)` — the lower-confidence-bound gate for safe policy improvement.**
  With `alpha` set, `certified` requires the confounding verdict *and* that the target policy's
  calibrated downside beat the logging policy's, and the bound is reported in the new
  `DecisionCertificate.conformal_lcb` field (`None` when the gate did not run; the default keeps
  the previous behaviour exactly). An uninformative (`-inf`) bound refuses rather than passes.
  `CertifiedPolicyAgent(..., alpha=...)` threads it through, so an agent gates its shipped policy
  on the conformal layer: a candidate with the better *mean* but a heavier downside is refused.
  `as_certificate` now reports `downside-not-certified` rather than `not-robust-to-confounding`
  when the finite-sample gate is what refused.
- **`FactoredCritic` + `CGFACriticConfig` / `CGFALosses` / `CGFAAdvantages` / `CGFAUpdateStats`**
  (`causalrl.agents.cgfa_critic`, exported top-level, `causalrl[torch]` extra) and
  **`factor_rewards` / `factor_gae` / `blend_advantages`** (`causalrl.agents.factored_advantage`,
  pure NumPy) — the **`K`-head critic that makes `factored_advantage` an algorithm**. Until now
  the module was named for CGFA-PPO (Cunha, Mian, French & Liu 2026, arXiv:2605.06066) but the
  whole computation was `V_i - baseline`; `examples/cgfa_ppo_example.py` conceded *"in a full
  CGFA-PPO, you'd have K value heads; here we use the same value"*. Implemented from the paper
  (no code ported): one value head per SCM parent of the return on a trunk shared with the scalar
  critic, each regressed on **its own** per-factor return `G_k = sum_i gamma^i (phi_k(s') - phi_k(s))`
  (Eq. 8-9); learnable mixture logits `w = softmax(beta)`; a state-conditional residual gate
  `g(s)` blending scalar and factored advantages (Eq. 11); and the **intervention-calibration
  loss** `L_cal` aligning each factor advantage with the SCM-predicted effect `eps_k` (Eq. 12).
  `objective()` assembles Eq. 13 and accepts the RL framework's surrogate so actor and critic can
  be stepped jointly (Algorithm 1 line 22). Tests pin **head differentiation** — on data where
  factors drive different observation coordinates, each head fits its own target >20x better than
  its neighbour's, and swapping the target columns inflates the per-factor residual >10x (both
  ratios collapse to 1 under a shared value head). `examples/cgfa_ppo_example.py` now trains real
  `K` heads against SCM-derived per-factor traces. Documented deviations: `L_cal`'s advantages are
  recomputed under the current parameters (stored ones carry no gradient, which would make the
  paper's ablation a no-op), `factor_gae(lam=1.0)` reconciles Eq. 8/10 with the "GAE truncation"
  prose, and `blend()` exists because Algorithm 1's line-12 ordering leaves `g` and `beta` — the
  two parameters the paper calls learnable — with no gradient path.
- **`run_no_regret` / `NoRegretRun`** (`causalrl.magames`, exported top-level) — the learning
  population that `cce_regret` / `certify_cce_do` were always written for. `magames` computed the
  quantity *"a no-regret population drives to 0"* and shipped no such population; `run_no_regret`
  plays a finite `CausalGame` (or a `Population`) for `rounds` rounds with one no-regret learner per
  agent free under `do`, and returns the realized empirical joint in exactly the form the
  certificate layer already accepts — `run.empirical_joint` (mapping) and `run.weights` (aligned
  with `cce_polytope(...).profiles`) both feed `cce_regret` unchanged, and `run.regret` is the
  measured `epsilon` for the finite-time route `certify_cce_do(..., no_regret=False,
  epsilon=run.regret)`. `run.regret_trace` records the measured regret at log-spaced horizons, so
  the convergence is evidence rather than assertion.
- **`NoRegretLearner` / `RegretMatching` / `MultiplicativeWeights`** (`causalrl.agents.no_regret`,
  exported top-level) — `causalrl.agents.base.Agent` implementations of two published no-regret
  algorithms: regret matching (Hart & Mas-Colell, *Econometrica* 2000, on external regrets, via
  Blackwell approachability; parameter-free) and Hedge / multiplicative weights (Freund & Schapire,
  *JCSS* 1997; anytime or horizon-tuned theory rate by default). `observe(payoffs)` is the
  full-information update on the counterfactual payoff vector; `Agent.update(obs, action, reward)`
  is the bandit case, expanding the one realized payoff by inverse-propensity weighting (EXP3, Auer
  et al., *SICOMP* 2002, with `explore` supplying the uniform mixing). This is the first import edge
  between `magames/` and `agents/`.
- **`OnlineCausalMBRL`** (`causalrl.agents.online_causal_mbrl`, exported top-level and from
  `causalrl.agents`) — an agent that learns its SCM *while acting* instead of from a fixed table.
  It keeps an observational buffer alongside one interventional buffer per intervention target;
  `refit()` recomputes the **interventional Markov equivalence class** with
  `discover_interventional` and fits one SCM per member with `fit_scm_mec`, and that set of SCMs is
  the belief. `act()` plans inside it — `thompson` (draw one member: Thompson sampling over
  structure, Ortega & Braun, [arXiv:1303.4431](https://arxiv.org/abs/1303.4431)), `average`
  (marginalise the structure out) or `robust` (maximin over members) — and `probe()` returns the
  intervention target whose effect the members disagree about most, predictive disagreement
  standing in for expected information gain. `belief_size()` / `structure_uncertain()` /
  `history()` are first-class outputs, so an agent that still does not know its structure can say
  so instead of committing to an arbitrary member. The alternating loop is Sun et al., *Learning by
  Doing*, Science China Information Sciences 2024
  ([arXiv:2402.04869](https://arxiv.org/abs/2402.04869)); needing observational *and* experimental
  data under confounding is Bareinboim & Forney (MABUC) and Forney, Pearl & Bareinboim. No code is
  ported. `examples/online_causal_mbrl.py` runs three data diets on a synthetic world whose
  six-member I-MEC disagrees about the optimal action, so observation alone cannot succeed at any
  sample size: the observational-only arm holds all six for the whole run and so deploys the wrong
  action about five rounds in six, while the two arms that experiment collapse the belief to one
  member within a round or two and reach zero regret. It reports the
  share of seeds whose belief still contains the *true* DAG beside the belief size, because a
  collapsed belief is not thereby a correct one.
- **`BatchAgent`** (`causalrl.agents.base`, exported top-level) — the agent interface split. `Agent`
  requires `update`, but ten of its subclasses implemented it as an empty body: they are batch
  learners whose policy comes from `fit`/`ingest_offline`, and a single reward carries nothing they
  can use. `BatchAgent` supplies the no-op once and states why, so a third of the agent surface no
  longer claims an online contract it does not honour. Fully additive — `BatchAgent` subclasses
  `Agent`, so `isinstance` checks and online harnesses are unaffected.
- **`unpack_transitions` / `TransitionBatch`** (`causalrl.state`, exported top-level) — the shared
  validate-and-columnise step for feature-space agents (non-empty, features from *this* encoder,
  actions in range). `FittedQIteration` and `BoundedFittedQIteration` had hand-written copies with
  paraphrased error messages, which is worse than duplication that reads identically: the two could
  drift and no reader could tell whether a wording difference was meaningful.
- **`API_TIERS`** (exported top-level) — the 255-name public surface partitioned by what a reader is
  trying to do (`core`, `identification`, `modelling`, `decision`, `inference`, `integration`), with
  a 14-name core as the entry point. Tested to be a true partition of `__all__`, so a new export
  cannot be added without being placed.
- **`FunctionalManskiBounds`** (`causalrl.bounds.functional`, exported top-level) — the per-cell
  Manski bound generalised to a function of state features. `causal_q_bounds` bounds
  `E[R | do(a), s]` for a discrete `s` from the cell's propensity and mean; here both become fitted
  functions, `lower(x,a) = mu(x,a)*e(x,a) + r_min*(1-e(x,a))` and likewise for the upper. With
  indicator features it reproduces `causal_q_bounds` to ~1e-4 (asserted). Nuisances are
  **cross-fitted**, because in-sample plug-in bounds are optimistically *tight* — the
  anti-conservative direction, which is the dangerous one for a bound — and an `OverlapDiagnostic`
  reports where estimated propensities leave the interval near-vacuous versus suspiciously narrow.
- **`BoundedFittedQIteration`** (`causalrl.agents.bounded_fitted`, exported top-level) — envelope
  propagation over features, recovering the causal bound `FittedQIteration` had to give up. With
  `L`/`U` the lower/upper envelopes, `U_h(x,a) = upper_reward(x,a) + E[max_a' U_{h+1}(X',a') | x,a]`
  and symmetrically for `L`. The recursion preserves the envelope because `max` and conditional
  expectation are both monotone, and **no transition tensor or generative model appears** — the
  successor distribution enters only through an expectation, which is a regression. Verified on a
  confounded-action / unconfounded-transition MDP: the envelope contains the true interventional
  `Q*` at every cell and step, at ~38% of the vacuous width, on a fixture where the naive
  confounded mean picks the wrong action outright.

  Gated exactly as `DOVI` is: multi-step propagation raises `UnverifiedAssumptionError` unless
  `transition_assumption="unconfounded"`, since the continuation expectation is taken over the
  *logged* successor distribution and a confounder driving the dynamics would make it
  non-interventional. `allow_heuristic=True` runs it anyway and the certificate reports `EMPIRICAL`
  with `downgraded_from="bounded"`. Even a certified run keeps a hedge: correct specification of the
  outcome and propensity models is an assumption the tabular bound never needed, and every
  certificate records it with the overlap diagnostic attached.
- **`StateEncoder` / `OneHotEncoder` / `IdentityEncoder` / `RBFEncoder` / `FeatureTransition`**
  (`causalrl.state`, exported top-level) — the observation-side counterpart to set-valued
  interventions. The tabular agents ask for `n_states` and index by `int`, forcing a discretisation
  before the causal machinery is reached, even though the estimation core (cross-fitted DML,
  ANM/neural mechanisms, continuous bounds) never needed one. An encoder maps an observation to a
  feature vector and everything downstream works in feature space. The tabular case is *contained*,
  not discarded: `OneHotEncoder` spans every function on a finite state set, and the fitted backup
  over those features reproduces the tabular one to numerical tolerance (asserted in the tests).
- **`FittedQIteration`** (`causalrl.agents.fitted`, exported top-level) — finite-horizon backward
  induction over encoded features, the continuous-state counterpart of `DOVI`. Keeps DOVI's
  recursion and replaces the `(H, S, A)` table and `(S, A, S)` transition tensor with one fitted
  regressor per `(step, action)`. The regressor is the duck-typed `causalrl.estimate.nuisance
  .Regressor` protocol the DML estimators already use, so the control layer went continuous without
  a new dependency.

  **It does not inherit DOVI's guarantee, and says so.** DOVI caps optimism with a Manski bound per
  `(state, action)` cell; in feature space there are no cells, so `FittedQIteration` falls back to
  a global cap — with per-step reward bounded by `reward_max`, the return from step `h` cannot
  exceed `reward_max * (H - h + 1)`. That is valid without any function-class assumption and much
  weaker than the per-cell bound. `certificate()` reports `Kind.EMPIRICAL` with an explicit
  `downgraded_from="bounded"` hedge, and `is_certified` is `False`. The inherited
  `observe_transition(state: int, ...)` hook raises rather than silently discarding a transition it
  cannot represent.
- **`InterventionSpace` / `Intervention` / `InterventionalAgent` / `ScalarAgentAdapter`**
  (`causalrl.intervention`, `causalrl.agents.interventional`, exported top-level) — the set-valued
  action vocabulary the rest of the library already spoke. `do()` takes a `Mapping[str, value]` and
  `pomis` returns *sets*, but `Agent.act` returned an arm index, so a multi-variable intervention
  could be identified and never executed. `InterventionSpace` states which variables are
  manipulable **in a given context** and to which values; `assignments()` turns an intervention set
  into the arms an agent chooses between; `InterventionalAgent` returns an intervention rather than
  an `int`; `ScalarAgentAdapter` lifts any existing arm-indexed agent into the new contract without
  rewriting it. `Agent` is unchanged — this is additive.
- **`AdmissibleInterventions`** (`causalrl.identification.intervention_sets`, exported top-level) —
  POMIS recomputed for the variables each context actually permits, memoised on the manipulable
  set. Restricting that set is a *latent projection* (Lee & Bareinboim r40, Thm. 4), **not** a
  filter of the unconstrained POMIS: projecting a variable away can introduce possibly-optimal sets
  the unconstrained enumeration never listed, so filtering loses optimality. `arms()` composes it
  with an `InterventionSpace` to give an agent its admissible interventions directly.
- **`PinnedMechanism`** (`causalrl.scm.fitters`, exported top-level) — deploy a **known**
  structural equation at a node while `fit_scm` still learns the rest, for the ordinary case where
  a documented rule sits beside behaviour with no closed form. Noise enters additively, so a pinned
  node stays invertible and its counterfactuals identified. A model mixing pinned and learned nodes
  carries the new `provenance="mixed"` (gated for L3 exactly like `"fitted"`); an all-pinned model
  is `"specified"`. Pinned nodes are listed by `FitReport.pinned_nodes` and still scored — for them
  `holdout_score` tests the asserted equation rather than measuring a fit.
- **`Deadline`** (`causalrl.deadline`, exported top-level) — a monotonic per-decision wall-clock
  budget, accepted by `InterventionalAgent.act`. Cooperative and advisory: nothing interrupts a
  running computation, so an agent that honours it keeps a usable incumbent answer and returns it
  when the budget is gone.
- **`cce_polytope` / `cce_bounds` / `cce_regret` / `certify_cce_do`** (`causalrl.magames`, exported
  top-level) — partial identification of a learning population's time-averaged behaviour by the
  coarse-correlated-equilibrium polytope of a (possibly `do()`-intervened) finite game. Both bound
  endpoints are linear programs solved by a new dependency-free two-phase simplex (the core still
  ships without scipy). `cce_bounds` accepts a uniform or per-agent `epsilon` relaxation;
  `cce_regret` measures the realized regret of a joint distribution, and passing it as `epsilon`
  to `certify_cce_do` gives the **finite-time** certificate — the bound binds at the horizon
  actually run, with no asymptotic no-regret assumption. Certificate ladder: `IDENTIFIED` when the
  functional is constant over the polytope, `BOUNDED` under assumed-or-measured no-regret,
  `EMPIRICAL` abstention when the interval is vacuous or the premise is unavailable.
- **`PoissonGLMFit` and `BayesianLinearFit`** (`causalrl.scm`, exported top-level) — two more
  `fit_scm` mechanism families: a log-link Poisson GLM fitted by IRLS for count nodes
  (`invertible=False`, scored by held-out log-likelihood), and a Bayesian linear structural
  equation whose posterior over `(intercept, weights, sigma)` is sampled by NUTS and exposed as
  `mechanism.posterior` (`invertible=True`, posterior-mean mechanism, `causalrl[numpyro]` extra —
  the name imports without it and only `fit()` raises). A fitted `StructuralCausalModel` is also
  now documented and tested as a **world model an agent acts in**: it drops straight into
  `StructuralCausalBanditEnv` / `CausalEnvWrapper` with no adapter, so `do()`-arm rollouts and
  persistent `set_intervention` levers run against learned mechanisms
  (`examples/learned_scm_policy.py` learns from confounded logs, plans inside the model with
  Thompson sampling, and scores the resulting policy in the true world).

- **`LoggedDecisions` + `FeatureDecisionLog` + `PositivityReport`** (`causalrl.data.logged`,
  exported top-level) — **the certificate layer no longer speaks only in arm indices.** 3.0 gave the
  *planning* half of the library richer types (`Intervention`, `FeatureTransition`) and stopped
  there: `certify_policy` and `conformal_action_value` still took `Sequence[int]`, so an
  `InterventionalAgent`'s output could not reach the functions the README points it at without
  round-tripping through an arm codebook. That inverted the headline claim, and it inverted the
  stated maturity split, since the certificate layer is the half meant for real data.
  `LoggedDecisions` states what off-policy certification actually needs from a log — outcomes,
  logging propensities, target matches, target-action propensities — and both certificate functions
  are now generic in the action type rather than carrying a `Sequence[int] | Sequence[Intervention]`
  union that would push the representation question out to every call site.
  `ConfoundedTrajectoryDataset` satisfies it unchanged. `PositivityReport` keeps "checked, no gaps"
  and "could not check" distinguishable: a tabular log can report the propensity of an action nobody
  took in a state, a feature-space log cannot, and the second now hedges and forces an infinite
  test-point bound rather than passing quietly.
- **`Agent.observe_step`** — the representation-neutral driver hook. `observe_transition` takes
  state indices, so a driver had to discretise before the agent saw anything and a feature-space
  agent could not receive a transition at all. The default forwards to `observe_transition`, so
  every existing agent and driver is unchanged. Also `buffered_transitions()` on both fitted agents
  (the online buffer was write-only) and `BoundedFittedQIteration.fit(transitions=None)` refitting
  from it, matching `FittedQIteration`.
- **`fit_scm_bounded` + `BoundedSCMFit` / `BoundedNodeFit`** (`causalrl.scm.bounded_fit`) — **bound
  the confounded mechanisms instead of refusing the graph.** `fit_scm` raised on any bidirected
  edge, which is the one move this library tells everyone else not to make. The split is per node
  and finer than "the graph is confounded": a mechanism is recoverable by regression on its parents
  exactly when the noise at that node is independent of them, so what breaks identification is a
  bidirected edge between a node and its OWN parent — a graph with `A <-> B` where `B` is not a
  parent of `A` still has every mechanism identified. The rest get `FunctionalManskiBounds`, reused
  rather than reimplemented, with `value_ranges` required rather than defaulted. Returns
  `BoundedSCMFit`, not an SCM: a confounded fit has no single mechanism at the bounded nodes, and a
  type promising point answers would reintroduce the problem.
- **`CausalGraph.assert_complete_parents(*nodes, reason=...)` + `complete_parents` /
  `has_complete_parents`** — assert that a node's observed parents are ALL its parents.
  `PinnedMechanism` asserts a node's *equation*; nothing asserted the *absence of unobserved
  parents*, which is the part that converts a bound into a point estimate. No observational test
  supplies it; a design does (randomised assignment, a feature flag, an experimenter's schedule, a
  rule-based policy). It drops the bidirected edges at those nodes, since a latent common cause of
  `A` and `Y` IS an unobserved parent of `A`, and declaring both at once now raises. The `reason` is
  mandatory and travels into the identification certificate as a `checkable=False` assumption, so a
  claim resting on it never looks like one the graph earned alone.
- **`localize_mechanism_shift` + `ShiftReport` / `MechanismShift`** (`causalrl.transport.localize`)
  — **find which mechanisms shifted, instead of being told.** `Regime`, selection diagrams,
  `identify_transport` and `transported_effect` all took the selection set as an input; nothing
  helped you find it. The test is exact: the mechanism at `V` is invariant across regimes precisely
  when `V` is independent of the regime label given `Pa(V)`, so this is the library's own CI test
  with the regime indicator as one argument, once per node. `ShiftReport.selection` is in the form
  `identify_transport` consumes, which closes the loop. Certificate is `EMPIRICAL` (failing to
  reject invariance is not proof of it), every node's p-value is reported rather than only the
  rejections, and the supplied graph's correctness is recorded as the unfalsifiable assumption it is.
  Related to Invariant Causal Prediction (Peters, Buhlmann & Meinshausen, JRSS-B 2016); no code ported.
- **`Anytime` + `AnytimeInterventionSearch` / `SearchReport`** (`causalrl.agents.anytime`) —
  **`Deadline` is load-bearing.** It shipped in 3.0 as a type nothing consumed: it appeared in
  `InterventionalAgent`'s signature, whose docstring said a deadline-honouring agent "should keep a
  usable incumbent answer at all times", and nothing typed that or met it. `Anytime` states the
  contract; `AnytimeInterventionSearch` implements it, checking the deadline between candidates
  rather than only between rounds. A search stopped by its budget examined a subset of what it was
  asked to, so `SearchReport`'s certificate carries a budget-truncated `Hedge` with
  `downgraded_from="exhaustive-search"` — search completeness reported like identification status,
  never silently assumed.
- **`Continuous` / `Discrete` / `InterventionDomain`** (`causalrl.intervention`) — **continuous
  action domains.** `InterventionSpace.domains` was finite value tuples only, and `assignments()`
  refused above 100k arms with a docstring diagnosing exactly this: at that size the problem needs
  a search, not an arm list. `state.py` had already argued the tabular *state* interface was the odd
  one out because the estimation core never needed a discretisation — which applies verbatim to
  actions. A dose, a budget, a duration or any other quantity chosen on a scale is now expressible,
  with `permits` / `project` /
  `sample` alongside the existing `assignments` (which raises on a continuous domain rather than
  gridding one). Named `Continuous` not `Interval` (`causalrl.Interval` bounds an estimand) and
  `InterventionDomain` not `Domain` (`causalrl.Domain` is the transport domain).
- **`confidence_sequence` + `sequential_policy_comparison` / `ConfidenceSequence` /
  `SequentialVerdict`** (`causalrl.ope.sequential_test`) — **anytime-valid policy comparison.**
  Every other claim in `causalrl.ope` is fixed-sample, and a fixed-sample interval is valid at the
  sample size you declared *before* looking. Nobody works that way, and "stop when it looks
  decisive" inflates the error rate without limit. A confidence sequence is valid at every sample
  size simultaneously, so that becomes a legitimate stopping rule. Normal-mixture boundary of
  Howard, Ramdas, McAuliffe & Sekhon (Annals of Statistics, 2021); formula-level, no code ported.
  Deliberately not routed through `Certificate.ci`, which means fixed-sample. Honest scope, in the
  certificate's assumptions: the guarantee is about sampling error under repeated looking, not
  confounding, and it does not compose with the MSM bounds into one joint guarantee.
- **`certify_fitted_query` + `FidelityReport`** (`causalrl.scm.fidelity`) — **gate a fitted model's
  query on its fidelity in that regime.** A fitted SCM answers any `do()` put to it and nothing says
  whether its mechanism was any good in that part of the world. A fidelity gate, NOT a calibrated
  counterfactual interval: conformal coverage is for factual predictions drawn exchangeably with a
  calibration set, and a counterfactual query is not, so a "conformal counterfactual interval" would
  carry a claim it has not earned. This runs the outcome's own mechanism forward at the observed
  parent values in the matching rows and compares with the recorded outcomes — no back-door
  reasoning, so a large error means only that the mechanism does not describe this regime. A regime
  with no matching rows is flagged separately as extrapolation. The answer is always reported;
  gating changes what it is claimed to be.

- **`TrajectoryLogBuilder` + `EpisodeWriter`** (`causalrl.data.builder`) — build a `TrajectoryLog`
  while the producer is still running. `TrajectoryLog` was build-once: `__init__` and `from_rows`
  want every row up front and `scan` only slices a log that already exists, so a live producer (an
  online controller, a running experiment, a control loop at some sampling rate) had to accumulate
  its own list and construct the log only after the run stopped — which meant `stream_policy_value`,
  written for exactly that streaming shape, could not be fed by one until there was nothing left to
  stream. Rows land through `push` or through the `episode(...)` context manager that fixes
  `episode_id` for the block; a log built incrementally is indistinguishable from one built by
  `from_rows` on the same rows, down to the fingerprint. `freeze()` is a repeatable snapshot rather
  than a terminal operation, so a producer can take a mid-run certificate without stopping, and an
  earlier snapshot is never mutated by later pushes.

### Changed (BREAKING)
- **`certify_conformal_interval` no longer takes `query`, and emits `EstimandSpec(query="see")`.**
  It previously defaulted to `query="counterfactual"` — a string label with no counterfactual
  mathematics behind it: split conformal around a fitted prediction consumes no causal assumption,
  and `weights` only move the observational law to a shifted one. *Migration:* delete the argument.
  A caller who passed `query="counterfactual"` was labelling an observational prediction interval
  and should move to `conformal_action_value` (below), which computes the propensity ratio and
  records the assumptions that license an interventional claim; a caller who passed anything else
  was relabelling the same interval and loses nothing.
- **`PopulationAgentView` → `LinearGaussianPopulationEnv`** and **`agent_causal_env_view` →
  `linear_gaussian_population_env`** (`causalrl.magames.views`, both also renamed in the top-level
  export list). The class never was an agent: it is a hand-written linear-Gaussian data-generating
  process that never updates from experience, exposed as a `CausalEnvProtocol` — "agent" was the
  name of a variable inside it, and the old name promised a learner the module does not contain
  (for a learner, see `run_no_regret` above). No deprecation shim: this is a 3.0.0 breaking rename.
  **Migration:** `from causalrl import agent_causal_env_view` →
  `from causalrl import linear_gaussian_population_env`; `PopulationAgentView(...)` →
  `LinearGaussianPopulationEnv(...)`. Constructor arguments, fields and the `sample` / `do` /
  `noise_ledger` behaviour are unchanged, so only the two names need editing.
- **The decision front door drops its clinical-trial parameter names for the RL ones its own
  docstrings already used.** No deprecation shims — this is a 3.0.0 breaking rename cycle — and no
  numerics, defaults or control flow changed; most call sites pass these positionally and are
  unaffected.
  - **`certify_decision(outcomes=, treated=)` → `certify_decision(rewards=, actions=)`**
    (`causalrl.identification.decision`). The docstring already said *"`outcomes` are logged
    rewards"* and *"the off-policy (IPS) value contrast"* — only the parameter names disagreed.
    **Migration:** a keyword call site renames `outcomes=` → `rewards=` and `treated=` → `actions=`.
  - **`DecisionCertificate.decision` now reads `"prefer action 1"` / `"prefer action 0"`**, not
    `"prefer treated"` / `"prefer control"` — the action labels `certify_decision` passes into
    `certify_estimate`'s general `labels=` are no longer `("treated", "control")`. An 80-arm bandit
    log no longer comes back with a "treated" verdict. **Migration:** a caller asserting on the
    exact string updates it; `.recommendation` (`"act"` / `"abstain"`) was already the intended
    read and is unaffected.
  - **`estimate_sequential_value(treatments=, outcome=)` and `certify_sequential_value(treatments=,
    outcome=)` → `(actions=, reward=)`** (now `causalrl.ope.sequential`), threaded through every
    internal helper (`_fingerprint`, `_check_shapes`, `_dr_fold`, `_stage`, `_gcomp`) and through
    `sequential_ice_values`, so the module has no `treatments` left underneath the public rename.
    The nuisance-model parameters (`outcome_model`, `propensity_model`) are a different concept —
    a pluggable regression model, not the reward array — and are unchanged. **Migration:** rename
    the two keyword arguments at any keyword call site.
  - **`causalrl.transport.estimate.certify_sequential_transport` →
    `certify_transported_policy_value`.** It already emits `EstimandSpec(query="policy_value")`;
    the new name is the true one. **Migration:** rename the import / call; its own `outcome=` /
    `target_actions=` parameters (the outcome *column name* and the per-stage target action) are
    unchanged.
  - **`causalrl.interop.dowhy.from_dowhy_estimate` → `policy_contrast_from_dowhy`** and
    **`causalrl.interop.econml.from_econml_cate` → `policy_from_econml_cate`.** Neither was
    exported top-level. **Migration:** rename the import; both adapters' own `outcomes=` /
    `treated=` keyword arguments are unchanged.
- **Off-policy evaluation is one package, `causalrl.ope`.** The OPE surface was spread across five
  packages with no single place to import it from — a symptom of the library's RL half being an
  afterthought. It now has one home. **No numerics, defaults or control flow changed; this is a
  module move plus re-exports, and the top-level API is byte-for-byte the same surface:
  `from causalrl import causal_q_bounds, msm_policy_value_bounds, certify_policy, ipw_value,
  stream_policy_value, estimate_sequential_value, …` all still work, unchanged.** What moved:
  - **`causalrl.ope.ipw`** — `ipw_value` (from `causalrl.eval.ope`, module deleted) and
    `stream_policy_value` (from `causalrl.estimate.streaming`, module deleted). The two ways to
    reweight logged rewards now sit together.
  - **`causalrl.ope.sequential`** — the whole of `causalrl.estimate.sequential` (module deleted):
    `SequentialValueEstimate`, `sequential_ice_values`, `estimate_sequential_value`,
    `certify_sequential_value`.
  - **`causalrl.ope.bounds`** — the value-side sensitivity family, out of
    `causalrl.identification.bounds`: `causal_q_bounds`, `ipw_sensitivity_bounds`,
    `msm_policy_value_bounds`, `msm_contribution_bounds`, `msm_per_step_bounds`,
    `msm_stratified_bounds`. `causalrl.identification.bounds` keeps what identification itself
    needs — `Interval`, `manski_bounds`, the pivotality layer (`PivotalityCertificate`,
    `pivotality_certificate`, `mi_flip_threshold`, `confounding_bias_bound`,
    `confounding_bias_per_step_bounds`) and `tipping_gamma`, which takes a `gamma -> Interval`
    callable and so depends on no particular bound.
  - **`causalrl.ope.certify`** — `certify_policy`, out of `causalrl.scale`. `causalrl.scale`
    re-exports it, so `from causalrl.scale import certify_policy` still works and the scale story
    (train elsewhere with `causalrl.scale.d3rlpy`, certify here) still reads end to end.

  **Migration:** only a *module-path* import needs editing, and only for the paths above — e.g.
  `from causalrl.identification.bounds import msm_policy_value_bounds` becomes
  `from causalrl.ope.bounds import msm_policy_value_bounds`. `causalrl.bounds` and
  `causalrl.estimate` keep re-exporting what they re-exported before (`causalrl.estimate`'s
  `stream_policy_value` now resolves lazily, so `import causalrl.ope.ipw` does not re-enter a
  half-initialised `causalrl.estimate`), and `causalrl.ope` itself resolves lazily through module
  `__getattr__` — eager binding there would close `ope.certify` → `identification.decision` →
  `ope.bounds` into an import cycle.
- **Task guide 6, `examples/guides/06_learn_the_scm_while_acting.py`** — the first guide that
  *trains* an agent rather than scoring one someone else trained. `OnlineCausalMBRL` starts from an
  off-policy log whose observational contrast reverses the causal one, finds six DAGs it cannot
  choose between (five of which deploy the wrong action), runs its own randomized `do(A)`
  experiments through `observe(..., intervention=...)`, and watches the I-MEC collapse to one
  member as exact regret falls to zero. Documented in `docs/guides.md`; run in CI by the existing
  `examples/guides/*.py` glob.

### Changed
- **`conditional_mutual_information` is 5-10x faster** and bit-identical (max deviation 1.1e-16 over
  160 randomised cases, pinned against the textbook definition in the suite). It is the inner loop
  of PC, FCI and the interventional and invariance variants, so its constant factor decides how
  large a problem `discover` can take.
- **The PC/FCI skeleton is now PC-stable** (Colombo & Maathuis, JMLR 2014). The old loop read the
  live adjacency sets while removing from them, so **the discovered graph could depend on the order
  the variables arrived in**. Each conditioning-set size now tests against a snapshot taken before
  any removal at that level. This is a correctness fix, and it can change the graph `discover`
  returns on data where the old order-dependence was active.
- `InterventionSpace` gained domain objects: `values(variable)` raises `TypeError` on a continuous
  domain (an interval has no arm list) and `assignments()` propagates it, while the new
  `domain(variable)` returns the domain itself. A raw value tuple still means `Discrete`, so
  construction from 2.x is unchanged.
- `fit_scm`'s refusal on a confounded graph now names `fit_scm_bounded`, which takes that graph.
- **`act()` on the back-door planners is now a policy, not a constant.**
  `BackdoorAdjustedAgent`, `DiscoveryBackdoorAgent`, `TransportBackdoorAgent`,
  `FunctionApproxBackdoorAgent` and `GFormulaBackdoorAgent` used to return `argmax_a E[Y|do(a)]`
  from `fit` time and discard the `observation` argument entirely. Each now caches its fitted
  interventional outcome model and **reads it at the observation**: the tabular agents look the
  action values up in the observed back-door stratum, `FunctionApproxBackdoorAgent` evaluates
  `qhat(a, z)` at the observed confounder, and `GFormulaBackdoorAgent` evaluates its per-action
  T-learner at the observed covariate row — so its `act` is exactly the sign of the `cate` it
  already computed, the same CATE-to-policy conversion `from_econml_cate` performs for a
  third-party estimator. The arm that wins on average need not win in any given stratum, so this
  changes the action returned for a unit whose conditional contrast disagrees with the marginal
  one. **Migration:** pass the conditioning variables by name (`agent.act({"Z": 1})`,
  `agent.act({"age": 42, "smoke": 1})`) to get the contextual decision. An observation carrying
  *none* of them — including the `{"state": 0}` a 2.1.0 caller passes — still returns the marginal
  `argmax_a E[Y|do(a)]` unchanged. A *partial* set of conditioning variables now raises `KeyError`
  rather than silently answering a different query.
- **One description, everywhere.** `pyproject.toml`, `README.md`, `mkdocs.yml`, `docs/index.md`,
  `CITATION.cff` and `causalrl/__init__.py` gave two different answers to "what is this?" across six
  places — the package metadata said *"Causal reinforcement learning: the 9-task causal RL taxonomy, made
  runnable."* while the README PyPI renders directly beneath it said *"Causal intervention-selection
  and causal-RL research tools."* All now carry the first sentence. The README's scope caveat is
  sharpened rather than dropped: the **planners and environments** are the demo-scale half, the
  **decision, certificate and OPE layers** are the half that runs on real data, and the recorded
  real-data finding stays a negative (`docs/results/real-data.md`). "How it compares" now
  maps the RL side too (`d3rlpy` trains, `causalrl.scale.d3rlpy` bridges, `certify_policy` decides),
  and `docs/api.md` leads with agents and environments instead of putting them behind graph algebra.
  Added `Topic :: Scientific/Engineering :: Information Analysis` and the `offline-rl` /
  `off-policy-evaluation` keywords; PyPI's trove list has no reinforcement-learning classifier, so
  none was invented.
### Removed
- **`causalrl.interference`** — `ExposureMapping`, `ExposureContrast`, `adjacency_from_matrix`,
  `neighbourhood_count`, `neighbourhood_fraction`, `any_neighbour_treated`, `population_share`,
  `direct_effect`, `spillover_effect` and `total_effect` are gone, with the module and its
  top-level exports. They were added earlier in this same unreleased cycle and never shipped in a
  release, so no released API is affected.

  **Why.** The module estimated the Aronow & Samii (2017) direct / spillover / total contrasts by
  exposure-stratified cell means. That is correct causal inference, but it is not reinforcement
  learning and it could not be made into any: nothing under `agents/` or `envs/` referenced it, and
  nothing could. Every multi-agent surface the library actually has already knows the same
  decomposition *exactly* rather than by estimation — `magames`' `CCEPolytope.deviation_gains[k, j]`
  **is** the own-action (direct) effect at realized profile `j`, in closed form, and it is what
  `cce_regret`, `cce_bounds` and `certify_cce_do` are built on; `meanfield` (removed below, for the
  identical zero-consumer reason) had `payoff(own_action, fraction)` as **exactly** the
  `population_share` exposure mapping, as a known function. Meanwhile every environment in
  `envs/suite/` is single-actor and
  `ConfoundedTrajectoryDataset` carries no unit or peer index, so the library cannot produce the
  logged multi-unit data the estimators exist for. The module's entire coupling to the rest of
  `causalrl` was one import of `NotIdentifiableError`, and it returned a bare point estimate with no
  `Certificate` — an island from the causal half as well as the RL half.

  **What to do instead.** For a population of interacting agents, build it as a `Population` of
  `AgentType`s and use `causalrl.magames`: `cce_polytope(...).deviation_gains` gives the exact
  own-action effect at every profile, `cce_regret` its population summary, and `certify_cce_do` a
  certificate over the time-averaged behaviour. The anonymous `N → ∞` case (`causalrl.meanfield`) is
  removed below, for the same reason, and currently has no replacement. For cross-sectional
  SUTVA-failure analysis — which is out of scope for a reinforcement-learning library — compute the
  exposure column directly with numpy and stratify, then hand the resulting contrast to
  `certify_estimate` via `PolicyValueContrast` if you want the sensitivity band. Full decision
  record: `.superpowers/sdd/PLAN/interference-decision.md`.
- **General statistics tooling with no RL referent** — a library-wide audit tested every remaining
  symbol against one question: can anything under `agents/` or `envs/` reach it? These could not, so
  they are gone:
  - **`causalrl.bounds.continuous`: `certify_mean`, `certify_quantile`, `moment_diagnostic`,
    `tail_index_hill`, `weighted_quantile`, `bootstrap_quantile_ci`, `MomentDiagnostic`** — a Hill
    tail-index diagnostic, weighted/bootstrapped quantiles, and a heavy-tail-aware mean certificate,
    with their top-level exports. `certify_mean` additionally emitted `EstimandSpec(query="do", …)`
    for a computation containing no intervention at all — misleading provenance on a plain sample
    statistic was part of why it goes. `msm_sensitivity_bounds` and `certify_sensitivity_bounds` —
    the actual marginal-sensitivity-model kernels in the same module — are unaffected and remain
    exported. No in-library replacement is offered; this was general-purpose statistics, not a
    causal-RL primitive — reach for `numpy`/`scipy` directly.
  - **`causalrl.estimate.streaming.stream_quantile_certificate`**, with its top-level export. Its own
    docstring said it plainly: *"not a causal effect."* `stream_policy_value` — the self-normalised
    off-policy value estimator that shared the module — is unaffected, and moved to
    `causalrl.ope.ipw` (above).
  - **`causalrl.backends.quantile_sketch`** — the module and `GKQuantileSketch` — is deleted. It
    existed only to back `stream_quantile_certificate`; nothing else imported it.
  - **`causalrl.experimental.ope`** — the module and `confounding_sensitivity_bounds` — is deleted.
    Its own module docstring called its contents *exploratory utilities, not validated estimators*,
    and its own test asserted it was not part of the public API. The published bound is
    `causalrl.ope.bounds.msm_policy_value_bounds` (population OPE) or
    `ipw_sensitivity_bounds` (per-unit).
  - **`causalrl.meanfield`** — `MeanFieldGame`, `mean_field_equilibria`, `best_response_fraction`,
    `certify_mean_field_equilibrium`, `UNSTABLE` — is deleted. It was already outside the frozen
    top-level API (reachable only as `causalrl.meanfield`, per its own docstring: *"Evaluation-only
    (no learning)"*) and had zero consumers outside its own test.
  - **`causalrl.estimate.nuisance`'s `Classifier` / `LogisticRegressor` / `Regressor` /
    `RidgeRegressor`** are no longer re-exported from `causalrl.estimate` (they were never in the
    top-level `causalrl` API, so this is not a breaking change to anything documented). The module
    remains fully importable directly — `from causalrl.estimate.nuisance import Classifier` — and
    `agents/fitted.py`, `agents/bounded_fitted.py`, `bounds/continuous.py` and `bounds/functional.py`
    all continue to depend on it internally; it is a hand-rolled mini-sklearn kept for their sake,
    not a public estimation surface.

### Fixed
- **Every exported name now has an API-reference entry.** 129 of 255 were missing, including `Agent`,
  `CausalMBRLAgent` and `CausalThompsonSampling` — the README's own headline example.
  `mkdocs --strict` never caught it because mkdocstrings validates the references that exist, not
  the ones that are absent; `test_every_export_appears_in_the_api_reference` now does, resolving
  through the lazy export map so a renamed export is checked against the attribute it points at.
- **`BoundedFittedQIteration` no longer redefines `TransitionAssumption` as `str`.** It now imports
  `causalrl.agents.dovi.TransitionAssumption`, which is the `Literal["unknown", "unconfounded"]` the
  codebase already had — the sibling definition silently discarded that narrowing.
- **`FunctionalManskiBounds.fit` annotates `actions` as an integer array**, which is what it has
  always required and coerced.

### Added (experimental)
- **`LinearCyclicSCM.stability_margin` / `spectral_abscissa` / `max_stable_learning_rate`** —
  E-stability diagnostics of the mean dynamics `x' = (B - I)x + u`: a positive margin is strictly
  weaker than contractivity and licenses convergence of damped adaptive unrolling.
- **`compare_equilibrium_unrolling(..., learning_rate=gamma)`** — unrolls the damped adaptive
  dynamics `x + gamma (Bx + u - x)`; certifies `IDENTIFIED` on the strictly larger
  stable-mean-dynamics class. Every hedge now carries the stability diagnostics, so a
  non-contractive-but-stable system reports the learning rate that *would* certify it.

## [2.1.0] - 2026-07-11

Phase 5 — experimental cyclic SCM support. Feedback systems (control loops, coupled steady states)
are *cyclic* SCMs; the core is acyclic-only. This minor adds a first, **experimental** cyclic layer
under `causalrl.experimental.cyclic`, restricted to documented solvable classes and hedging outside
them. Fully additive; nothing in the stable public API imports it.

> **Stability:** `causalrl.experimental.cyclic` is on the 2.x-experimental track — not API-frozen
> and **outside causalrl's semver guarantees** until promoted out of `experimental/`. Import paths
> and signatures may change in any minor.

### Added (experimental)
- **`CyclicCausalGraph`** — a directed graph that may contain cycles, carrying its
  strongly-connected-component structure and the Forré-Mooij *acyclification*.
- **`sigma_separated`** — σ-separation, the Markov property for cyclic graphs (Forré & Mooij;
  Bongers et al.). Computed by acyclification and delegated to the shipped d-separation, so it
  **coincides with d-separation on acyclic graphs by construction** (verified over random DAGs).
- **`LinearCyclicSCM`** — a linear cyclic SCM `x = B x + u`. `solve` / `sample` return the
  reduced-form equilibrium `N((I-B)⁻¹μ, (I-B)⁻¹Σ(I-B)⁻ᵀ)` when `I-B` is invertible, and a **typed
  hedge** (never an arbitrary solution) when it is singular. Solvability via det/SVD; contractivity
  via the spectral radius; `do` cuts incoming edges and pins the node; `context` pins exogenous noise.
- **`compare_equilibrium_unrolling`** — does the long-run unrolled `do()` converge to the
  equilibrium `do()`? Returns a `Certificate`: `IDENTIFIED` for contractive linear systems (with the
  measured gap), `EMPIRICAL`/hedged otherwise. The unrolled side is the exact linear mean dynamics
  `x_{k+1} = B x_k + E[u]`.

## [2.0.0] - 2026-07-10

Phase 4 — interop & the 2.0 flip: the first stable major. **One breaking change** (announced by a
`FutureWarning` since 1.5), plus additive interop that lets any external stack — SBI/NumPyro,
d3rlpy, or an arbitrary simulator — drive the certificate layer. See `docs/migration-2.0.md`.

### Changed (BREAKING)
- **Certificates by default** (§10): `identify_effect`, `ipw_sensitivity_bounds`, and
  `msm_policy_value_bounds` now return a unified `Certificate` when `return_certificate` is unset —
  `identify_effect` an `IDENTIFIED` certificate, the two bound routines a `BOUNDED` certificate. Pass
  `return_certificate=False` for the legacy `Estimand` / `Interval` (a supported, non-deprecated
  escape hatch). The certificate wraps exactly the same numerics (byte-stability pinned). Error
  behaviour is unchanged. This is the only breaking change; no other return type changed and no
  public name was removed.

### Removed
- The pre-2.0 certificate-default-flip `FutureWarning` and the private `causalrl._deprecation`
  helper (the flip they announced has happened).

### Added
- **SBI/NumPyro → `Regime` bridge** (§10): `regimes_from_posterior` turns a posterior over
  environment parameters into a set of calibrated `Regime`s (a `Regime` can mark a mechanism swap
  via a selection node); `PosteriorRegimeSampler` (bootstrap + posterior-mean); duck-typed
  `regimes_from_numpyro` / `regimes_from_sbi_posterior`; `across_regimes` returns the `[min, max]`
  envelope of a functional across the ensemble — quantifying a claim across calibrated configurations.
- **Generic columnar-simulator adapter** (§10): `ColumnarSimulator` / `simulator_from_callables` wrap
  a row-emitting simulator into a `CausalEnvProtocol`, so any simulator supports causalrl by emitting
  the `TrajectoryLog` schema — no bespoke integration, no dependency on the simulator.
  `check_conformance` validates a would-be simulator. Worked example in `examples/`.
- **Deepened d3rlpy path** (§10): `TrajectoryLog` ↔ `MDPDataset` both directions, `policy_actions`
  (a duck-typed trained-policy `do()` handle), `certify_fqe` (fitted-Q evaluation as an honest
  `EMPIRICAL` certificate), and `certify_policy` retargeted onto the unified `Certificate` via the
  shipped `as_certificate` adapter.
- **Docs**: five runnable, CI-executed task guides (`examples/guides/`), a 2.0 migration guide, an
  assumption glossary, an expanded API reference, and a JOSS paper draft. Dedicated CI lanes verify
  the fresh install of the `[scale]` and `[interop]` extras.
- **Generality lint** (§12.4 / invariant I7): `tools/generality_lint.py` scans the public surface of
  `src/causalrl` — identifiers (camel/snake sub-tokens) and docstrings (whole words) — against a
  seed application-domain-noun denylist and fails CI on any leak, keeping the core domain-agnostic.
  Runs as a dedicated `generality` CI lane and inside the main test matrix
  (`tests/test_generality_lint.py`). Completes the v2.0 Definition-of-Done ("generality lint active").

## [1.7.0] - 2026-07-10

Phase 3 — scale & data plane: the same certificates at simulator scale. Single-pass streaming
estimators run over columnar `TrajectoryLog`s (in memory or streamed from Parquet) without
materialising the log, and an optional JAX backend mirrors the NumPy numerics for vectorised
sampling and kernels. Fully additive; every new routine returns a unified `Certificate`. No new
required dependencies — the JAX backend is an isolated optional extra, and the NumPy streaming core
is the always-tested default.

### Added
- **Streaming sufficient statistics** (§9): `causalrl.backends.streaming.StreamingMoments`
  (Chan parallel-merge running count/mean/variance) and `WeightedStreamingRatio` (self-normalised
  Hájek weighted mean with a one-pass influence-function SE and a Kish-ESS overlap diagnostic).
  Mergeable and order-independent; exact agreement with one-shot NumPy.
- **Streaming quantile sketch** (§9): `causalrl.backends.quantile_sketch.GKQuantileSketch` — a
  Greenwald-Khanna ε-approximate summary answering quantiles within a hard `ε·n` rank-error bound
  (exposed as `error_bound` and recorded in certificate provenance, I8) in sub-linear space;
  mergeable with the ε guarantee preserved.
- **Streaming certificate kernels** (§9): `stream_policy_value` (self-normalised importance-sampling
  off-policy value with a CI and an effective-sample-size overlap hedge, I3), `stream_msm_bounds`
  (streamed columns → exact Tan closed form → a `BOUNDED` certificate of `E[Y(1)]`), and
  `stream_quantile_certificate` (tail/quantile targets via the GK sketch). Each consumes a
  `TrajectoryLog` or a Parquet log streamed batch-by-batch. Lazily exported from the top level.
- **Columnar streaming helpers** (§9): `TrajectoryLog.sorted_by_key` and `iter_parquet_batches`, and
  a shared `causalrl.data.streaming_join.KeyJoiner` that joins a decision's cells across batches with
  an O(1) carry-over buffer for key-sorted logs. End-to-end acceptance demo: a Phase-2 population env
  → Parquet → a streamed OPE certificate that recovers the Monte-Carlo ground truth within its CI.
- **JAX scale backend** (§9, optional `[jax]` extra): `causalrl.backends.jax` —
  `vmap_sample_linear_gaussian` (vmapped SCM sampling under explicit PRNG keys),
  `batched_do_linear_gaussian` (`do()` over an intervention grid), and `ipw_value_jax` mirroring the
  NumPy accumulator. `get_namespace` gains duck-typed JAX dispatch (never imports JAX unless handed a
  JAX array). Identical seeds ⇒ identical results across NumPy and JAX within tolerance (the
  determinism/parity acceptance). Isolated on a dedicated py3.11 CI lane and coverage-omitted, so it
  cannot destabilise the default matrix (JAX ships no py3.14 wheels).
- **Benchmark guard**: `benchmarks/bench_streaming.py` asserts streaming↔one-shot exactness, the
  sketch ε bound, and end-to-end streamed-OPE correctness, and reports throughput (hard-fail on a
  >2× relative regression). The shipped 874× MSM / exact-counterfactual guards are untouched.

## [1.6.0] - 2026-07-10

Phase 2 — the multi-agent core: first-class multi-agent causal decision problems built on the shipped
one-shot `CausalGame`. Fully additive; every new inferential routine returns a unified `Certificate`
with an honest epistemic `Kind` (I2). No new dependencies (the PettingZoo adapter is duck-typed).

### Added
- **`magames/` — typed populations + equilibrium certificates** (§8.1): `AgentType` / `Population`
  are typed agent templates with explicit parameter sharing that materialise a `CausalGame`;
  `LearnerTopology` caps the strongest `Kind` a certificate may claim about the population (I2 —
  single-learner `IDENTIFIED`, simultaneous/centralised `EMPIRICAL`). `certify_equilibrium` certifies
  a pure profile is a robust (tol-)Nash equilibrium, optionally **under an intervention** `do` that
  forces some agents' actions — hedging when a free agent would deviate. Requesting `IDENTIFIED`
  under an `EMPIRICAL`-only topology raises `KindNotLicensedError` (never a mislabelled certificate).
- **Per-agent `CausalEnv` views** (§8.1): `PopulationAgentView` / `agent_causal_env_view` expose one
  ego agent inside a fixed population as a `CausalEnvProtocol` (`sample` / `do` → `TrajectoryLog`), so
  the Phase-1 DR estimators apply to it directly — single-learner-in-population OPE that matches the
  Monte-Carlo ground truth.
- **PettingZoo interop** (§8.3): `causalrl.interop.pettingzoo.pettingzoo_to_trajectory_log` rolls out
  any PettingZoo `ParallelEnv`-shaped object under per-agent policies into a `TrajectoryLog`
  (`entity_id` = agent). Fully duck-typed — PettingZoo is never imported (the DoWhy/EconML house
  style) — so a real benchmark or a lightweight stand-in drives it unchanged.

### Experimental
- **`causalrl.meanfield`** (§8.2, unstable, evaluation-only): the `N → ∞` limit of a symmetric
  two-action population — `MeanFieldGame` + `mean_field_equilibria` (fixed points of the
  best-response-to-population-fraction map) + `certify_mean_field_equilibrium` (`EMPIRICAL`).
  Deliberately absent from the frozen top-level API; outside semver guarantees until promoted (§14).

### Notes
- No new dependencies. The optional PettingZoo backend is duck-typed; install PettingZoo yourself to
  run the adapter against a real multi-agent benchmark.

## [1.5.0] - 2026-07-10

Completes the Phase-1 continuous causal core: the five items 1.4.0 deferred now ship. Fully additive
on top of 1.4.0 — no shipped signature, field, or behaviour changed (the three routines below gain
only an optional keyword-only parameter); the `certify_decision` byte-for-byte regression pin and the
`bench_causal_core` fast-path guards are preserved. "2.0" stays reserved for the certificate
default-flip, which this release begins deprecating toward.

### Added
- **Conditional normalizing-flow mechanisms** (§7.1, torch): `ConditionalFlowMechanism` — a
  composition of conditional affine maps interleaved with a fixed invertible `LeakyReLU`, strictly
  monotone in the scalar noise, so exact abduction and exact continuous counterfactuals extend to a
  non-affine flow family. `abduct_invertible` generalises exact noise recovery to any
  `InvertibleMechanism` (location-scale and flow); `abduct_location_scale` now delegates to it.
- **NUTS / NumPyro posterior abduction** (§7.1): `abduct_nuts` draws the exact exogenous-noise
  posterior by a No-U-Turn Sampler, with the mechanism forward passed as a JAX callable; returns a
  pure-NumPy `NUTSNoisePosterior`, and `certify_nuts_counterfactual` yields an `EMPIRICAL`
  certificate. Optional slow path behind the new **`[numpyro]` extra** (lazy, duck-typed import),
  verified on a dedicated CI lane.
- **Sequential DR / LTMLE** (§7.2): `estimate_sequential_value` / `certify_sequential_value` —
  finite-horizon policy value via iterated-conditional-expectation g-computation and a cross-fitted
  sequentially doubly-robust (LTMLE-style) backward recursion, under sequential ignorability (an
  explicit non-checkable assumption; per-stage positivity failures hedge, I3). At horizon 1 the DR
  path recovers the single-stage DR ATE. `sequential_ice_values` exposes the per-unit ICE backbone.
- **Sequential / policy-value transport estimation** (§7.5, hedge-first): `certify_sequential_transport`
  is identified only in the one subcase where the selection difference is confined to the baseline
  distribution (a population shift, downstream mechanisms shared) — reweighting the source sequential
  g-computation to the target baseline marginal; any selection node on a time-varying covariate,
  treatment, or outcome hedges (I3), with `transport_regret_certificate` the floor.

### Changed
- **2.0 certificate-default-flip `FutureWarning`** (I9): `identify_effect`, `ipw_sensitivity_bounds`,
  and `msm_policy_value_bounds` gain a keyword-only `return_certificate: bool | None` (typed via
  `@overload`). Unset → the current return type plus a `FutureWarning` that 2.0 will return a
  `Certificate` by default; `False` → the current type silently; `True` → the certificate now
  (equivalent to the shipped `*_certified` variant). All internal callers opt out, so shipped
  wrappers and the byte-pin stay byte-identical and warning-free. This starts the ≥1-minor
  deprecation window that matures at the 2.0 flip.

### Notes
- New optional dependency extra `[numpyro]` (NumPyro + JAX), gated to Python < 3.14 and never
  installed in the main CI matrix; the NUTS backend module is excluded from the coverage gate and
  exercised on its own lane. No change to the core dependency set.
- Still deferred within 1.x: streaming/JAX-vectorised estimator kernels (Phase 3) and the mechanics
  of the 2.0 flip itself (Phase 4).

## [1.4.0] - 2026-07-10

Phase 1 — the continuous causal core: identification-aware estimation, partial identification for
continuous / heavy-tailed / transported targets, finite-sample conformal wrappers, and continuous
mechanisms with posterior abduction. Fully additive on top of 1.3.0; every new inferential routine
returns a unified `Certificate`. No shipped signature or behaviour changed; the `certify_decision`
byte-for-byte regression pin and the `bench_causal_core` fast-path guards are preserved.

### Added
- **`estimate/` — identification-aware DR/DML estimation** (§7.2): `certify_effect` compiles a graph
  query into a back-door plan (`identify_effect` → `backdoor_adjustment_set`) and estimates the ATE
  with plug-in, self-normalised IPW, AIPW, or cross-fitted DML (influence-function CIs), returning an
  `IDENTIFIED` certificate. Non-identifiable or front-door/general-ID queries hedge (never a silent
  point); destroyed positivity downgrades to a hedge (I3). Pure-NumPy default nuisances
  (ridge/logistic) + sklearn-style pluggable — no scipy/sklearn hard dependency. `estimate_ate` /
  `EffectEstimate` expose the estimators directly. `Certificate` gains an additive optional `ci`.
- **`bounds/` — estimated-propensity MSM + heavy-tail/quantile targets** (§7.3):
  `msm_sensitivity_bounds` bounds `E[Y(1)]` under Tan's MSM with *estimated* propensities (reduces
  exactly to `ipw_sensitivity_bounds` on the known-propensity path); `moment_diagnostic` (Hill
  tail-index + finite-variance) with `certify_mean` downgrading a mean request to a median on
  infinite-variance data (I3); `certify_quantile` / `weighted_quantile` with percentile-bootstrap
  CIs. The package re-exports the shipped nominal-propensity kernels.
- **`conformal/` — finite-sample coverage** (§7.4): `conformal_quantile` (weighted, covariate-shift
  aware), `split_conformal_interval`, `cqr_interval` (conformalized quantile regression), and
  `certify_conformal_interval` (`EMPIRICAL`, exchangeability recorded). Marginal coverage ≥ 1 − α.
- **`transport/` — data-plane transport estimation** (§7.5): `certify_transported_effect` decides
  transportability via the shipped `transport_formula`, then estimates the transported mean from
  source/target observational data (direct = the source interventional mean transfers; adjustment =
  reweight source conditionals by the target covariate marginal); non-transportable → hedge.
- **`scm/continuous/` — neural mechanisms + posterior abduction** (§7.1, torch): `MLPMechanism`,
  the invertible `LocationScaleMechanism`, exact `abduct_location_scale`, the amortized-VI
  `AmortizedGaussianAbduction`, and `certify_counterfactual` (`IDENTIFIED` for exact inversion,
  `EMPIRICAL` for VI; a posterior-predictive check recorded as a checkable assumption).

### Notes
- No new dependencies: the estimation / bounds / conformal / transport layers are NumPy-only; the
  continuous mechanisms use the existing `[torch]` extra.
- Deferred to a later 1.x minor: conditional normalizing-flow mechanisms and NUTS/NumPyro abduction;
  sequential DR / LTMLE and sequential-transport estimation; the 2.0 default-flip `FutureWarning`.

## [1.3.0] - 2026-07-10

The 1.x consolidation: one unified certificate protocol and a columnar data plane that every later
phase (continuous core, multi-agent, scale) builds against. Fully additive — no shipped signature,
field, or behaviour changes; the `certify_decision` byte-for-byte regression pin and the
`bench_causal_core` fast-path guards are preserved. "2.0" remains reserved for the breaking step
(flipping the certificate-returning defaults).

### Added
- **Unified `Certificate` protocol** (`causalrl.certify`): one serializable certificate —
  `Certificate` with `Kind` (`IDENTIFIED` / `BOUNDED` / `EMPIRICAL`), `EstimandSpec`, `Assumption`,
  `Witness`, `Hedge`, and `Provenance` (library version, seeds, data fingerprint, graph hash,
  timestamp), plus `to_json` / `from_json` round-tripping. `as_certificate` adapts the shipped
  `DecisionCertificate`, `PivotalityCertificate`, and `TransportRegretCertificate` onto it
  (act/abstain ↔ present/absent hedge; MSM/MI outputs → `BOUNDED`).
- **Certificate-returning routine variants**: `identify_effect_certified` (`IDENTIFIED`, witness =
  the do-free ID formula), `ipw_sensitivity_bounds_certified` and `msm_policy_value_bounds_certified`
  (`BOUNDED`, MSM Γ recorded as an `Assumption`). The bare functions are untouched.
- **Columnar `TrajectoryLog`** (`causalrl.data.trajectory`): the canonical long/tidy trajectory
  schema — a pure-NumPy in-memory core (always available) with lazy Arrow/Parquet IO behind the new
  optional `[data]` extra (`pip install causalrl[data]`), `scan()` streaming, dense pivot helpers,
  and content-hash fingerprinting. A **lossless two-way bridge** with `ConfoundedTrajectoryDataset`
  keeps the d3rlpy path working unchanged.
- **`Regime`** (`causalrl.regime`): a labeled data-generating configuration (selection-marked
  variables + parameters) built on the transport `Domain`; hashable, serializable, and composable
  (`a | b` with conflict detection).
- **Environment/noise protocols** (`causalrl.protocols`): `CausalEnvProtocol`, `NoiseLedger` /
  `NoisePosterior`, a duck-typed `SCMCausalEnv` conformance for `StructuralCausalModel` (emits
  `TrajectoryLog`; torch-free), and a white-box `DictNoiseLedger`.
- **`graph_hash`** (`causalrl.graphs`): a canonical, order-invariant ADMG fingerprint for
  certificate provenance; and a NumPy-only array-API dispatch skeleton (`causalrl.backends`).
- `docs/dev/architecture-map.md` — the Phase-0 repo audit reconciling the layout with the 2.0 plan.

### Deprecated
- In causalrl 2.0 the bare inferential routines (`identify_effect`, `ipw_sensitivity_bounds`,
  `msm_policy_value_bounds`, …) will return a `Certificate` by default. The `*_certified` variants
  are the forward-compatible surface today; the eager `FutureWarning` lands in a pre-2.0 minor
  (emitting it now would cascade through the internal bounds call graph, including the byte-pinned
  path).

### Scope
- Deferred to a later 1.x minor (not required by this release): the Gymnasium `CausalEnvWrapper`
  → `CausalEnvProtocol` conformance, an ID/gID Hypothesis + brute-force cross-check, and the
  black-box noise `posterior()` path (amortized abduction — Phase 1).

## [1.2.0] - 2026-07-03

The confounded-offline-RL scale path: d3rlpy trains, causalrl certifies. Learn a policy with any
d3rlpy offline algorithm, then bound whether its improvement over the behaviour policy survives
hidden confounding — causalrl supplies the causal layer, not a new trainer. Backward compatible.

### Added
- `causalrl.certify_policy` — certify a learned policy's off-policy value improvement
  `V(pi) - V(behaviour)` against hidden confounding under Tan's marginal sensitivity model. The
  learned policy is supplied as its chosen action per logged transition (e.g. a d3rlpy policy's
  greedy prediction), so the certificate needs no trainer dependency; the nominal logging
  propensities come from the dataset's empirical `behavior_propensity`. Returns a
  `DecisionCertificate`.
- `causalrl.scale.d3rlpy.to_mdp_dataset` — bridge a `ConfoundedTrajectoryDataset` into a d3rlpy
  `MDPDataset` (tabular states one-hot encoded). New optional `scale` extra
  (`pip install causalrl[scale]`); the d3rlpy import is lazy so causalrl core never depends on it.
  Runnable example under `examples/scale_d3rlpy_certify.py` and a Scale guide in the docs.

### Scope
- One-step / terminal-return contrast; the per-step cumulative-reward extension uses
  `msm_per_step_bounds`. The behaviour value is the logged empirical return (on-policy, unconfounded);
  the MSM sensitivity is on the logging propensities. d3rlpy owns training.

## [1.1.0] - 2026-07-03

The decision certificate becomes the ecosystem's confounding-robustness front door: any off-policy
value contrast — yours, DoWhy's, or EconML's — can now be certified against hidden confounding
through one typed seam. Backward compatible: `certify_decision`'s existing signature and outputs are
unchanged (its raw-logs path is byte-for-byte identical, pinned by a regression test).

### Added
- `causalrl.certify_estimate` + `causalrl.PolicyValueContrast` — the general decision front door.
  `PolicyValueContrast` is the typed seam (per-unit outcomes, logging propensities, and two target
  policies' action probabilities); `certify_estimate` runs the marginal-sensitivity-model tipping
  layer over any `V(pi_on) - V(pi_off)` contrast, plus the structural pivotality layer when the
  contrast carries a binary-arm reduction. `certify_decision` is now a thin wrapper over it and also
  accepts a pre-built `estimate=` (mutually exclusive with raw `outcomes` / `treated`).
- `causalrl.interop.dowhy.from_dowhy_estimate` and `causalrl.interop.econml.from_econml_cate` —
  adapters that pack a fitted DoWhy propensity-based estimate / an EconML CATE-induced policy into a
  `PolicyValueContrast`. New optional `interop` extra (`pip install causalrl[interop]`); the adapters
  are duck-typed and never import the third-party library. Runnable examples under `examples/`.
- `DecisionCertificate.recommendation` — a computed `"act"` / `"abstain"` verdict, so callers read
  the confounding-robustness verdict rather than the (possibly confounded) naive `decision` field.
- An interop guide in the docs and a certificate-headline section in the Tour.

### Scope (unchanged honesty rule)
- The MSM sensitivity is on the logging propensities: sharp when the two target supports are disjoint,
  valid-but-conservative otherwise. It does not certify an arbitrary outcome-model / doubly-robust
  point estimate. The EconML adapter is MSM-only — the CATE-induced policy is per-unit, not a fixed
  binary arm, so the structural pivotality layer does not apply.

## [1.0.0] - 2026-06-08

First stable release. The exported API converged over the 0.x line is now committed to under
semantic versioning: breaking changes to public names move the major version. No behavioural
change to existing kernels — this release adds one ergonomic front door over the decision stack
and promotes the package to Production/Stable.

### Added
- `causalrl.certify_decision` + `DecisionCertificate` — a one-call decision-certificate front
  door. Given confounded / off-policy logs of a binary decision ("is the treated arm better than
  the control arm?"), it composes the documented decision stack — the cheap sign-robustness
  certificate (`pivotality_certificate`) and, when logging propensities are supplied, the
  marginal-sensitivity-model tipping point (`tipping_gamma` over `msm_contribution_bounds`) — into
  a single call with a human-readable verdict. No new theory: an orchestrator over
  `causalrl.identification.bounds`, one-sided by construction (failure to certify is not evidence
  of a flip).

### Changed
- Development status promoted from Beta to Production/Stable.

## [0.99.7] - 2026-06-05

The decision-pivotality layer: certify sign-robustness of a naive contrast under hidden
confounding from the logging agent's information channel — the zeroth (cheapest) layer of the
decision stack, ahead of the MSM bands and `tipping_gamma` abstention. Additive,
backward-compatible public API.

### Added
- `causalrl.confounding_bias_bound` — upper bound on the omitted-variable bias
  `|naive − Z-adjusted|` from logged rows: total-variation form (sharp — attained with equality
  by an explicit two-point family at every parameter value) and the sharp mutual-information
  form `sqrt(MI/2 · (M₁²/p + M₀²/(1−p)))` (optimal KL split across arms; numerically attained
  to 0.999× in its small-MI working range). Strict positivity validation: strata missing an arm
  raise — a logger that conditions hard on the hidden variable destroys overlap, which is
  surfaced, not averaged away.
- `causalrl.mi_flip_threshold` — the decision-pivotality threshold `MI_flip`: the channel
  capacity (nats) below which NO hidden confounder can flip the naive sign. Combined with the
  data-processing inequality `MI(F;Z) ≤ MI(I;Z)`, the *information structure of the
  environment* (who can see what) caps the reachable confounding budget.
- `causalrl.pivotality_certificate` + `PivotalityCertificate` — one-sided sign-robustness
  certificate, two modes: measured-`Z` (post-hoc oracle/showdown data) and structural `mi_cap`
  (certify from the information rules alone, no outcome model, no analyst-chosen sensitivity
  parameter). One-sided by design: failure to certify is not evidence of a flip.
- `causalrl.confounding_bias_per_step_bounds` — sequential per-step credits, each bounded by
  its own per-step information channel; the average-budget (information) sibling of
  `msm_per_step_bounds`' uniform-odds budgets. Carries the growing-channel property: later
  decisions in imperfect-information play are systematically less protected.
- Promoted on the portfolio's promote-on-pass rule after verification against measured ground
  truth in three logged-game regimes (cheating logger / fair self-play / human play): the bound
  held in all three, and the certificate called every regime correctly — including *certifying*
  the fair self-play cell from its measured 7e-4-nat channel and correctly abstaining on the
  human-play cell. Proofs, tightness/converse, and the sequential theorem are documented with
  the research portfolio; the library ships the kernels and their tests.

## [0.99.6] - 2026-06-03

Transportability made operational for policies. Additive, backward-compatible public API.

### Added
- `causalrl.transport_regret_certificate` + `TransportRegretCertificate` — the transport-regret
  certificate: turns the transport engine's decision (`is_transportable_effect` /
  `transport_formula` on a `SelectionDiagram`) into an operational guarantee for a specific
  policy across the domain shift — a computable `Interval(0, span * mu)` upper bound on the
  policy's aggregate transfer regret, the selection-marked witness the policy must not trust
  off-distribution, and a vacuity check. Pure composition of existing engine outputs (no new
  identification theory; inherits `transport.py`'s conservatism).
- `causalrl.decision_flip_rate` — `mu`, the rate at which a policy's *executed trajectory*
  diverges under the do()-sweep on the selection-marked mechanism (the bound's valid scale: a
  single early flip cascades, so the single-decision rate under-counts and must not scale the
  bound).
- `causalrl.decision_abstain_mask` — per-unit abstention rule: fire where the policy's immediate
  greedy decision is not invariant to intervening on the witness.
- Promoted on its pre-registered promote-on-pass rule from the G1 "Spurious CoinRun"
  world-model-transfer arena (bound covered the realized transfer regret 10/10 seeds and stayed
  non-vacuous; abstention recovered the confused set; negative control silent). All exported at
  top level.

## [0.99.5] - 2026-06-03

Causal-sensitivity reporting. Additive, backward-compatible public API.

### Added
- `causalrl.tipping_gamma` — the sensitivity tipping point: the smallest marginal-sensitivity-model
  `gamma >= 1` at which a partial-ID bound first contains a reference value (default 0) — i.e. how
  strong unobserved confounding must be to overturn a sign / decision. The odds-ratio-scale analog
  of the E-value (VanderWeele & Ding, 2017) / Rosenbaum's `Gamma`; takes any `gamma -> Interval`
  callable (e.g. `msm_contribution_bounds`). Exported at top level.
- `examples/sensitivity_bounds.py` — worked example: MSM contribution bounds + `tipping_gamma`.

## [0.99.4] - 2026-06-02

Gymnasium conformance + CGFA-PPO primitive. Additive, backward-compatible public API.

### Added
- `CausalEnvWrapper` (Gymnasium causal wrapper): relaxed to accept envs with `scm=None`
  or without a `reward_node`; construction now succeeds in pass-through mode.  New
  `has_causal_interface` property reports availability.  `reward_parents`, `do`,
  `intervene`, and `set_intervention` raise the new
  `CausalInterfaceUnavailableError` (with an informative message) when the interface is
  disabled, rather than failing at construction.
- **Persistent interventional rollouts** on `CausalEnvWrapper`: `set_intervention(...)`,
  `clear_intervention()`, and the `active_interventions` property.  When an intervention
  is active, `reset` and `step` temporarily swap the wrapped env's live SCM to the
  pre-computed mutilated SCM (via `try/finally` that always restores the original).
- `factored_advantage` + `FactoredAdvantageConfig` (CGFA-PPO causal primitive,
  arXiv:2605.06066): decompose the advantage along the SCM parents of the return node.
  Framework-agnostic pure-NumPy primitive.
- Gymnasium env registration (`register_envs`): calling `import causalrl` now registers
  `causalrl/StructuralCausalBandit-v0` and `causalrl/FrontdoorBandit-v0` in the Gymnasium
  registry, enabling `gymnasium.make("causalrl/StructuralCausalBandit-v0")` and
  `gymnasium.make_vec(...)` vectorisation out of the box.  `register_envs` is exported at
  top level and is idempotent.
- `CausalInterfaceUnavailableError` exported at top level.
- `[examples]` optional extra (`pip install "causalrl[examples]"`): installs
  `stable-baselines3` and `torch` for the CGFA-PPO wiring example.

## [0.99.3] - 2026-05-31

Causal-core API + performance pass (pre-1.0). The partial-identification bounds now return a
tuple-compatible `Interval`; everything else is additive or backward-compatible.

### Added
- `causalrl.scm.ExogenousPosterior` and `StructuralCausalModel.abduct(evidence=None, *, known=None, ...)`:
  Pearl Layer-3 abduction as an explicit step. `abduct(known=...)` pins supplied (continuous /
  known) exogenous **exactly** — no rejection — enabling exact continuous counterfactuals, and
  lets you abduct once then `predict(do=...)` under many interventions.
- `causalrl.identification.bounds.Interval` — a tuple-compatible `NamedTuple(lower, upper)` for
  partial-identification bounds (`.lower` / `.upper`, still unpacks/indexes as a tuple).
- `causalrl.identification.bounds.msm_per_step_bounds` and `msm_stratified_bounds` — reusable
  cumulative-reward marginal-sensitivity-model kernels (additive per-step; weighted per-stratum,
  never wider than pooled — THEORY Prop 1). Exported at top level.
- `causalrl.identification.bounds.msm_policy_value_bounds` — off-policy marginal-sensitivity-model
  bounds on a target policy's value `V(π_t) = E[(π_t/e0) Y]` (self-normalised IPS under Tan's MSM
  on the logging propensity; Kallus–Zhou 2020). The off-policy generalisation of
  `ipw_sensitivity_bounds`, to which it reduces exactly for a constant target. Exported at top level.
- `causalrl.scm.build_unrolled_scm` — build a time-unrolled (sequential) SCM over a fixed horizon
  from a caller-supplied transition, enabling sequential counterfactuals (abduct → do → re-roll the
  trajectory under the same actions). Exported at top level.
- `causalrl.scm.LinearMechanism` — a linear (coefficient + bias) structural mechanism.
- Top-level re-exports from `causalrl`: `Interval`, the MSM kernels (`ipw_sensitivity_bounds`,
  `msm_policy_value_bounds`, `msm_per_step_bounds`, `msm_stratified_bounds`), `ExogenousPosterior`,
  and `build_unrolled_scm` are now importable directly from the package root; `causalrl.scm`
  resolves its torch-backed names lazily.
- `benchmarks/bench_causal_core.py` — guards the exact-counterfactual and closed-form-MSM
  fast paths (correctness to 1e-6 vs a scipy-LP reference; ≥5× speedup floor; observed 874×).

### Changed
- **Breaking:** `causal_q_bounds`, `manski_bounds`, `ipw_sensitivity_bounds` now return `Interval`
  instead of a bare `tuple[float, float]`. Tuple-compatible, so `lo, hi = ...` and `[0]/[1]`
  callers are unaffected; only `isinstance(x, tuple)`-strict or type-annotation-strict code differs.
- `StructuralCausalModel.counterfactual()` is now thin sugar over `abduct()` + `predict()`
  (behavior, signature, and rejection semantics unchanged).
- `do()`, `abduct(known=...)`, `counterfactual()`, and `predict(do=...)` accept **per-sample vector
  values** (leading dimension = unit count) in addition to scalars (scalars still broadcast).
- Intervention / known-noise mappings are typed `Mapping[str, Value]` (covariant) rather than
  `dict[str, Value]`, so `dict[str, float]` callers type-check; runtime behavior is unchanged.

## [0.99.2] - 2026-05-29

Packaging-only release; the library is identical to 0.99.1. The published source distribution
(sdist) now contains **only the library** — the local docs and experiment scripts are
excluded. Supersedes 0.99.0 and 0.99.1, whose sdists bundled those files.

### Changed
- `sdist` scoped to the library (non-library files excluded from
  the package; the wheel was already clean).

## [0.99.1] - 2026-05-29

First release published to PyPI (`pip install causalrl`). No library/API changes from 0.99.0 —
this is a documentation and packaging release.

### Changed
- Documentation overhaul: mkdocs-material theme with a structured navigation
  (Getting Started · Tour by Task · Tutorials · topic pages · API · Citing). The README is now a
  concise front page with a capability table and a "How it compares" section; the per-task tour
  moved into the docs (`docs/tour.md`).
- Release workflow switched to the canonical `pypa/gh-action-pypi-publish` trusted-publishing
  action, with inline setup notes.
- `CITATION.cff` version corrected to match the package.

## [0.99.0] - 2026-05-27

### Stable
- **API stabilized, humbly labelled v0.99** — a deliberate step short of a 1.0 tag while it settles
  in real use. The public API (the names exported from `causalrl`) follows semantic
  versioning. The full Bareinboim 9-task causal-RL taxonomy is implemented, with the depth
  extensions of v0.13–v0.20: the complete Shpitser–Pearl ID algorithm, gID, sID / mz / meta
  transportability, FCI (latent-confounder discovery), mixed Nash for any number of players,
  validated Manski and marginal-sensitivity-model OPE bounds, and a "reproducing the literature"
  gallery.

### Removed
- Deprecated shims: `POMISThompsonSampling` now requires `manipulable=` explicitly (arm-inference
  removed); the deprecated `causalrl.eval.ope.confounding_sensitivity_bounds` bridge is gone (use
  `causalrl.identification.bounds.ipw_sensitivity_bounds`).
- The partial hand-maintained `causalrl/__init__.pyi` stub — `py.typed` plus complete inline
  annotations (checked by pyright in strict mode) are now the authoritative types.

## [0.20.0] - 2026-05-27

### Added
- **"Reproducing the literature" gallery** (`tests/test_literature_classics.py` + a
  [docs gallery](docs/classics.md)): classic causal cases reproduced end-to-end with the library —
  Simpson's paradox (kidney stones), the front-door criterion (smoking → tar → cancer), Pearl's
  napkin, the instrumental variable (non-identified but Manski-bounded), the bow arc, and
  cross-domain transport (LA → NYC).
- **Difficult RL problems where causal beats associational RL**: MABUC (a confounding-aware bandit
  beats the naive one), the counterfactual "Greedy Casino" (acting on the counterfactual ≈ 0.80
  doubles the best fixed interventional arm ≈ 0.37), and curriculum-driven hard exploration (a causal
  prerequisite curriculum reaches a sparse goal flat Q-learning misses on the same budget).

## [0.19.0] - 2026-05-27

### Added
- **Validated partial-identification / OPE bounds** (closing the sensitivity-bounds gap):
  - `manski_bounds` — sharp no-assumptions (Manski 1990) bounds on `E[outcome | do(treatment)]` from
    observational data (the observational counterpart of `causal_q_bounds`).
  - `ipw_sensitivity_bounds` — the marginal sensitivity model (Tan 2006; Zhao–Small–Bhattacharya
    2019): an odds-ratio-Γ interval on the treated counterfactual mean that collapses to the IPW
    point at Γ=1, widens monotonically with Γ, and contains the truth once Γ exceeds the true
    confounding odds ratio. Validated against a confounded SCM with a known effect.

## [0.18.0] - 2026-05-27

### Added
- **Mixed-strategy Nash equilibria for three or more players** (taxonomy Task 9): `mixed_nash_equilibria`
  now handles any number of agents. Two-player games stay exact (rational support enumeration); games
  with ≥3 agents use support enumeration with a numerical Newton solve of the multilinear indifference
  system, and **every returned profile is verified to be an ε-Nash equilibrium**. Validated on a
  three-player cyclic matching game (recovers the uniform `(1/2, 1/2)` equilibrium).

### Changed
- `mixed_nash_equilibria` no longer raises `NotImplementedError` for more than two agents; it raises
  `CausalGraphError` only for fewer than two agents.

## [0.17.0] - 2026-05-27

### Added
- **FCI: causal discovery with latent confounders** (taxonomy Task 5): `discover_latent` learns a
  `PAG` (partial ancestral graph) without assuming causal sufficiency — PC skeleton + Possible-D-SEP
  refinement + the complete orientation rules R1-R10 (Zhang 2008, sound and complete for latent
  confounders and selection bias). `a <-> b` marks a latent confounder; a circle endpoint is
  undetermined by the equivalence class. Validated against the true MAG of the data-generating
  DAG-with-latents (latent-confounder detection and the M-bias collider), with per-rule unit
  fixtures for R1-R10.
- `PAG` (endpoint marks `o` / `>` / `-`, with `is_directed` / `is_bidirected` / `render`) and a
  Causal Discovery guide (`docs/discovery.md`).

### Changed
- Internal: the PC skeleton phase is factored into `_pc_skeleton`, shared by `discover` and
  `discover_latent` (no behaviour change to `discover`).

## [0.16.0] - 2026-05-27

### Added
- **Multi-domain and experimental transportability (mz / meta)** (taxonomy Task 4): a general
  engine resolves each c-factor of the target effect by searching the domains that can supply it.
  - `Domain` describes a source domain — its selection-marked variables and the surrogate
    experiments it offers.
  - `identify_transport_general` / `is_transportable_general` / `estimate_transport_general` decide
    and compute `P*(y | do(x))` across one or more `Domain`s plus the target. With a single
    observational source they coincide with `identify_transport`; with no selection and no
    experiments they reduce to the ID algorithm.
  - **mz**: a surrogate experiment in a source domain supplies a c-factor that no observational
    distribution can (validated: a source `do(X)` breaks a bow-arc hedge, matching simulation).
  - **meta**: invariant c-factors are contributed by different source domains (validated: an effect
    assembled from two sources marked on different covariates matches the target's true `do()`).
- A [Transportability guide](docs/transportability.md) with runnable covariate-shift, mz, and meta
  examples.

### Changed
- The single-source `identify_transport` now delegates to the general engine — behaviour-preserving;
  its signature and results are unchanged.
- Internal: S-node separation helpers moved to `causalrl.identification._separation` (shared by the
  transport code and the ID engine; no public API change).

### Notes
- At c-factor granularity, invariance is exactly "touches no selection-marked variable", so
  single-source observational transport was already complete; this release adds surrogate
  experiments and multiple source domains. The one remaining edge — a single c-factor identifiable
  only by *combining several experiments* — is reported non-transportable rather than guessed.

## [0.15.0] - 2026-05-27

### Added
- **Cross-domain transportability (sID)** (taxonomy Task 4): `identify_transport` /
  `is_transportable_effect` / `estimate_transported_effect` (and the `transport_estimand`
  `SelectionDiagram` adapter) decide and compute the target effect `P*(y | do(x))` across a
  selection diagram by routing each c-factor — invariant factors transfer from the source,
  selection-marked factors are identified from the target. With no selection it reduces to ID.
  Validated by simulation: under a covariate shift the transported estimate matches the target's
  true `do()` distribution (and differs from naively reusing the source). It subsumes the
  direct / S-admissible-adjustment cases; it is sound but not the *complete* sID.

### Fixed
- gID: Tian's `Identify` assumes its domain is a single c-component. Both gID and sID now route
  through `_c_factor_from`, which decomposes the domain into c-components before extracting — fixing
  a latent error on multi-component experiment/source domains (previous gID tests only hit the
  single-component case).

### Notes
- The complete sID (transport c-factors identifiable only by combining source and target) is still
  out of scope and reported as non-transportable rather than guessed.

## [0.14.0] - 2026-05-27

### Added
- **General identification from surrogate experiments (gID)** (taxonomy Task 4):
  `identify_effect_with_experiments` extends the ID recursion so that a c-factor observation cannot
  identify (a hedge) is instead obtained from an available experiment (Tian's `Identify`
  subroutine). `is_gid_identifiable` gives the decision and `estimate_effect_with_experiments`
  evaluates the estimand on observational plus randomized-experimental data. With no experiments it
  coincides exactly with the ID algorithm. Validated by simulation: the bow-arc and a
  confounded-mediator graph (neither observationally identifiable) are recovered from a surrogate
  experiment, matching the true `do()` distribution.

### Notes
- Full cross-domain transportability (the complete sID algorithm) remains out of scope: it reduces
  to a conditional-gID over an augmented selection diagram and is documented as the next frontier.
  Transportability stays at the direct / S-admissible-adjustment slice for now.

## [0.13.0] - 2026-05-27

Depth pass closing the taxonomy gaps surfaced by re-checking the library against the Bareinboim
causal-RL program page.

### Added
- **General causal-effect identification** (taxonomy Task 4): `identify_effect` runs the sound and
  complete Shpitser-Pearl ID algorithm, returning a do-free `Estimand` for `P(y | do(x))` in any
  ADMG or raising `NotIdentifiableError` with the witnessing hedge. `estimate_effect` evaluates the
  estimand on data; `is_identifiable_effect` gives the decision. Validated by simulation:
  back-door/front-door estimands match the true `do()` distribution, and the bow-arc and
  instrumental-variable graphs are correctly non-identifiable.
- **Interventional causal discovery** (Task 5): `discover_interventional` combines observational
  (L1) and experimental (L2) data, orienting edges incident to each intervention target by the
  invariance principle to recover the interventional essential graph.
- **Mixed-strategy Nash equilibria** (Task 9): `mixed_nash_equilibria` finds all equilibria of a
  two-player game exactly by support enumeration over rational arithmetic.
- **Curriculum-driven RL** (Task 7): `curriculum_q_learning` trains Q-learning through a sequence of
  subtasks with warm-start transfer, reaching a sparse target that flat learning misses.
- **"When to intervene"** (Task 2): `requires_experiment` reports when an experiment is necessary —
  exactly when the effect is not observationally identifiable.

### Changed
- `is_identifiable` now delegates to the complete ID algorithm, returning a definite boolean for any
  ADMG (no longer `None` for front-door-style cases).
- Documentation: the API reference and `guarantees.md` now cover the full taxonomy (tasks 3-9).
- Packaging: added `authors`, `keywords`, per-version classifiers, `Typing :: Typed`, and a
  Changelog URL to the project metadata.
- CI: the test matrix now spans Linux/macOS/Windows; added a 90% coverage gate, example-notebook
  execution (`nbmake`), and a `twine check` before publishing.
- Repository hygiene: added `SECURITY.md` and issue/PR templates; stopped tracking a reference PDF
  (`papers/*.pdf` is gitignored).

### Fixed
- `examples/offline_to_online.ipynb`: multi-stage `DOVI` now passes
  `transition_assumption="unconfounded"` (made mandatory by the correctness-hardening pass); the
  notebook previously raised `UnverifiedAssumptionError`.

## [0.12.0] - 2026-05-27

### Added
- **Causal game theory** (taxonomy Task 9, completing the 9-task taxonomy). `CausalGame` represents a
  finite game as a multi-agent causal influence diagram (a decision and a utility node per agent);
  `best_response`, `is_nash_equilibrium`, and `pure_nash_equilibria` reason about equilibria by
  enumeration. The canonical games recover their textbook pure equilibria: Prisoner's Dilemma (mutual
  defection), a coordination game (two equilibria), matching pennies (none). Faithful to Koller &
  Milch (MAIDs, 2003) and Hammond et al., *Reasoning about Causality in Games* (2023).
- `prisoners_dilemma`, `coordination_game`, `matching_pennies` demo games.

## [0.11.0] - 2026-05-27

### Added
- **Causal reward shaping** (taxonomy Task 8). `apply_potential_shaping` adds `gamma*Phi(s') - Phi(s)`
  to an MDP's rewards — policy-invariant for any potential (Ng, Harada & Russell, ICML 1999) — and
  `causal_potential` supplies the ideal potential `V*` from the causal model. With `TabularMDP`,
  `value_iteration`, and tabular `q_learning`, causal-potential shaping makes a sparse reward dense:
  the shaped learner reaches the optimal policy within a few episodes while unshaped Q-learning lags,
  and the optimal policy is provably unchanged.
- `make_sparse_chain_mdp` — the sparse-reward chain demo.

## [0.10.0] - 2026-05-27

### Added
- **Causal curriculum learning** (taxonomy Task 7). `causal_curriculum` orders skills by a
  topological sort of the causal/prerequisite graph (learn causes before effects),
  `is_valid_curriculum` checks an order respects prerequisites, and `PrerequisiteLearner` models
  causally-gated mastery (a skill is learned only once its parents are). On a skill chain/diamond the
  causal curriculum masters the goal while a prerequisite-violating order does not. Faithful to
  Bengio, Louradour, Collobert & Weston, *Curriculum Learning* (ICML 2009).
- `make_skill_chain` / `make_skill_diamond` prerequisite-graph demos.

## [0.9.0] - 2026-05-27

### Added
- **Causal imitation learning** (taxonomy Task 6). `is_imitable` / `imitation_backdoor_set` decide
  whether an expert can be imitated from observed demonstrations and return the observed back-door
  set to clone on; `CausalImitator` clones `P(A | Z)` and reproduces the expert's reward, while the
  `BehavioralCloning` baseline (cloning the marginal `P(A)`) is biased by the confounding.
  Conservative: returns `None` / `False` when no observed admissible set exists rather than a biased
  policy. Faithful to Zhang, Kumor & Bareinboim, *Causal Imitation Learning with Unobserved
  Confounders* (NeurIPS 2020).
- `ImitationEnv` (`make_imitation_diagram`, `generate_demonstrations`, `expert_policy`): a confounded
  one-step demo where the causal imitator matches the expert (~0.9) and naive BC is stuck near ~0.5.
- `is_backdoor_admissible` (the back-door criterion check) is now public, shared by transportability
  and imitation.

## [0.8.0] - 2026-05-27

### Added
- **Causal discovery** (taxonomy Task 5, learning causal models). `discover` runs the PC algorithm
  over discrete data — conditional-independence tests by thresholded conditional mutual information
  (`conditional_mutual_information`), then collider orientation and Meek rules R1–R3 — returning a
  `CPDAG`. `CPDAG.to_causal_graph()` bridges a fully oriented result into the rest of the library, so
  a discovered structure feeds straight into POMIS planning. Faithful to Spirtes, Glymour & Scheines
  (PC) and Meek (UAI 1995). Conservative: assumes causal sufficiency, and the bridge raises rather
  than guessing an orientation.
- `build_discovery_scm` / `sample_discovery_data` — a collider demo (`X→Z←Y`, `Z→W`) whose CPDAG is
  recovered from data and then handed to `pomis`.

## [0.7.0] - 2026-05-27

### Added
- **Transportability** (taxonomy Task 4, generalizability & robustness). `SelectionDiagram`
  represents a source/target pair differing in some mechanisms; `transport_formula` /
  `is_transportable` decide whether `P*(y | do(x))` transfers and return the transport formula
  (direct or S-admissible adjustment); `transported_effect` computes the transported estimate by
  reweighting source conditionals with the target covariate marginal. Conservative — returns `None`
  outside the supported class (no hedge-based sID completeness check). Faithful to Bareinboim &
  Pearl (AAAI 2012; J. Causal Inference 2013) and Pearl & Bareinboim (Statistical Science 2014).
- `make_transport_domains` — the canonical covariate-shift demo (`Z→X, Z→Y, X→Y`, selection on
  `Z`): the transport formula recovers the true target effect (~0.82) while naively reusing the
  source effect is biased (~0.58).
- `CausalGraph.directed_edges` and `CausalGraph.bidirected_edges` accessors.

## [0.6.0] - 2026-05-27

### Added
- **Counterfactual decision-making** (taxonomy Task 3, Layer 3). `counterfactual_expectation`
  returns `E[Y_{do(x)} | evidence]` and `effect_of_treatment_on_treated` returns the ETT
  `E[Y_{treated} − Y_{control} | X = treated]`, both computed on an executable
  `StructuralCausalModel` via abduction-action-prediction (`causalrl.identification.counterfactual`).
  Faithful to Bareinboim, Forney & Pearl, *Bandits with Unobserved Confounders: A Causal Approach*
  (NeurIPS 2015) and Pearl, *Causality* (2nd ed.) §8.2.1.
- `CounterfactualOptimalPolicy` — a model-based Regret Decision Criterion policy that decides by
  `argmax_a E[Y_{do(a)} | intent]` — and `CounterfactualBanditEnv` /
  `make_counterfactual_bandit_env`, a 3-arm confounded bandit. The counterfactual-optimal policy and
  a trained `CausalThompsonSampling` reach the per-intent optimum (~0.8); a confounding-naive agent
  is stuck at the best fixed intervention (the `do`-optimum, ~0.367).

### Changed
- Public environments now satisfy Gymnasium's checker, rollout helpers handle truncation, SCM
  sampling isolates Torch RNG state, executable SCM definitions validate their graph contract,
  and structural-bandit Thompson sampling supports bounded fractional rewards correctly.
- Multi-stage `DOVI` exposes whether transition-value propagation is causally certified, and
  `POMISThompsonSampling` accepts an explicit validated `manipulable` contract.
- Deterministic multi-seed benchmark reporting, API documentation, citation/contribution
  metadata, documentation CI, and release-only trusted PyPI publishing scaffolding were added.

## [0.5.0] - 2026-05-26

### Added
- **Non-manipulable variables** (extends taxonomy Task 2): `pomis` and
  `minimal_intervention_sets` accept an optional `manipulable` subset. With non-manipulable set
  `N`, POMIS equals the unconstrained POMIS of the latent projection onto `V\N` (Lee &
  Bareinboim, *Structural Causal Bandits with Non-Manipulable Variables*, AAAI 2019, R-40,
  Theorem 4); MIS simply filters to sets disjoint from `N`.
- `CausalGraph.latent_projection(keep)` — the Tian-Pearl / Verma latent projection.
- `make_frontdoor_env` (the R-40 front-door / cholesterol demo, with `Z` non-manipulable) and
  `NaivePOMISThompsonSampling`; the manipulability-aware `POMISThompsonSampling` reaches the
  `do(X)` optimum (~0.56) that the naive filter baseline (stuck at ~0.50 observation) cannot see.

### Changed
- `POMISThompsonSampling` infers its manipulable set from the environment's arms, so it
  respects non-manipulable variables automatically (identical behavior when all variables are
  manipulable).
- Stable causal-method contracts are now conservative: `StructuralCausalModel` executes
  explicit-latent DAGs only, `backdoor_adjustment_set` refuses latent-confounded treatments,
  and `is_identifiable` returns unknown for unsupported ADMG cases rather than an optimistic
  positive result.
- The qualitative `confounding_sensitivity_bounds` helper moved to
  `causalrl.experimental.ope`; its previous module path remains as a deprecated bridge and it
  is no longer part of the stable top-level exports.
- Stable public exports are loaded lazily. Core graph, POMIS, tabular-agent, and tabular-env
  use no longer requires PyTorch; install the `torch` extra for SCM/neural/Torch-backed
  components. Supported Python now begins at 3.11 and CI covers 3.11 and 3.14.

## [0.4.0] - 2026-05-26

### Added
- **POMIS engine** (taxonomy Task 2, "where to intervene"): `pomis` and
  `minimal_intervention_sets` compute the possibly-optimal / minimal intervention sets of a
  single-reward ADMG via MUCT (minimal unobserved-confounder territory) and the
  interventional border. Adapted from the MIT-licensed reference implementation of
  Lee & Bareinboim, *Structural Causal Bandits: Where to Intervene?* (NeurIPS 2018),
  github.com/sanghack81/SCMMAB-NIPS2018 (Copyright (c) 2018 Sanghack Lee).
- `StructuralCausalBanditEnv` — an SCM-backed bandit whose arms are interventions, plus the
  `make_confounded_chain_env` demo where observing beats every fixed intervention.
- `POMISThompsonSampling`, `BruteForceInterventionTS`, and `FixedSetThompsonSampling` agents;
  the POMIS agent converges to the optimal arm far faster than brute force and beats a naive
  fixed-set agent.
- `CausalGraph` gains `ancestors`, `descendants`, `induced_subgraph`, and `do_mutilate`.

## [0.3.0] - 2026-05-26

### Added
- Horizon-indexed **DOVI** (Deconfounded Optimistic Value Iteration): finite-horizon backward
  induction with Manski-bound-capped rewards; reduces exactly to the v0.2 backup at `H=1`.
- `SequentialDTREnv` — a genuinely confounded, multi-stage dynamic-treatment-regime environment
  with a foresight gap (the immediate-greedy and lookahead-optimal first actions diverge).
- Curated top-level public API with an explicit `__all__`:
  `from causalrl import DOVI, StructuralCausalModel, DTREnv, generate_logs, ...`.
- `py.typed` marker (PEP 561) so downstream consumers receive our type information.
- `LICENSE` file (MIT) and this changelog.

### Changed
- `SequentialMABUCEnv` rewritten to be genuinely confounded: a hidden confounder drives both
  logging and reward, so the naive per-context mean is biased above the true interventional value.
- Sharpened the Manski-bounds property tests (higher sample size, tighter propensity, smaller slack).
- Version is single-sourced from `pyproject.toml` and read at runtime via `importlib.metadata`.

### Fixed
- The offline-to-online example re-imported names already imported in an earlier cell, tripping
  ruff's `F811` and failing the CI lint step; the redundant imports are removed (the notebook
  runs identically). `ruff check .` is now clean across the whole repository, including notebooks.

## [0.2.0] - 2026-05-23

### Added
- Causal **offline-to-online** learning (taxonomy Task 1): `UCDTR`, `DOVI`, and
  `DeepDeconfoundedQ` agents that read confounded logs through causal bounds.
- Confounded environments: `DTREnv`, `ConfoundedGridworld`, `SequentialMABUCEnv`.
- Manski natural bounds (`causal_q_bounds`) and the offline-to-online evaluation harness.

## [0.1.0] - 2026-05-23

### Added
- Structural causal model core: `CausalGraph`, mechanisms, and `StructuralCausalModel` with
  `see` (L1), `do` (L2), and `counterfactual` (L3) queries.
- Scoped identification: back-door parent set and bow-arc detection.
- MABUC bandit slice with causal Thompson sampling that beats a confounding-naive baseline.

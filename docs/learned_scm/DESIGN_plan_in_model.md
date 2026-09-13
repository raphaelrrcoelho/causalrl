# Plan inside the learned model — `ModelBasedAgent`

- **Date:** 2026-08-17
- **Status:** Design, pending review. Next step: implementation plan (writing-plans).
- **Program position:** sub-project 4 of 4 in the learn-the-SCM program. Sequence `1 → 4 → 3 → 2`;
  sub-project 1 (`fit_scm`) is complete and on `main`.
- **Parent design:** `DESIGN.md` §11. Scope narrowed per the Task 15 audit (below).

## 1. Motivation

`fit_scm` gave the library a world model. Nothing plans in it.

The Task 15 audit (`PROGRESS.md`) localized the gap precisely: `CausalMBRLAgent` — the agent whose
premise is a causal model it plans in — **cannot consume a `StructuralCausalModel`.** All six of its
planners take a `CausalGraph` plus columnar arrays and build a per-action adjusted-value table
directly from data (`agents/mbrl.py:173`, `:432`); none has an SCM parameter. The fitted model is an
environment you can act in (`tests/test_learned_scm_as_env.py` runs one as a Gymnasium bandit) but
not a model any library agent plans in.

This sub-project closes that seam, and takes its acceptance criterion from the audit: *`CausalMBRLAgent`
accepts a `StructuralCausalModel` and plans in it* — not a general basket of in-model planning.

**Prior art in-repo.** `examples/learned_scm_policy.py` already fits two world models from the same
rows (causal vs confounder-blind), plans inside them with Thompson sampling, and scores the policies
in the true world: mean regret 0.000 vs 0.100 over 5 seeds, and 0.000 vs 0.000 on a randomized log
where structure buys nothing. Much of this sub-project is promoting that demonstrated pattern to a
first-class agent, then adding the horizon.

## 2. Goals / non-goals

**Goals**

- The agent owns the whole loop: `fit(data)` orients (if needed), calls `fit_scm`, and keeps the
  model; `act(obs)` plans in it.
- One-step planning that is *verifiable against the existing planners*, and multi-step planning that
  they structurally cannot express.
- Horizon generalization: fit a one-step transition once, plan at any depth.
- A falsifiable kill gate for each of the two halves.

**Non-goals (this phase)**

- Latent confounding in the fitted model — inherited from `fit_scm`, which raises on bidirected
  edges. Sub-project 2.
- Counterfactual data augmentation via `abduct`. It needs the unguarded `_abduct` twin
  (`DESIGN.md` §6) and is a separate capability from planning; planning is L2 only, so the `abduct`
  provenance guard never fires on this path.
- Learned policies / policy-gradient in the model. Planning here is decision-time (MPC), not a
  trained policy object.
- Beating model-free offline RL. See §5.

## 3. Architecture

Four units. The dependency arrow runs one way — bridge ← agent ← front door — and nothing existing
changes except `causal_mbrl.py`'s routing table and the top-level exports.

| Unit | Interface | File | Depends on |
|---|---|---|---|
| Transition bridge | `(fitted SCM, var names) → (Transition, Distribution)` | `scm/unrolled.py` | fitted mechanisms |
| Model-based planner | `data → fitted SCM → action` | `agents/model_based.py` (new) | bridge, `fit_scm`, `build_unrolled_scm` |
| Routing branch | `model_based=True → strategy="model_based"` | `agents/causal_mbrl.py` | planner |
| Gates | scripts + tests | `examples/`, `tests/` | all of the above |

### 3.1 The transition bridge (the risky unit)

```python
def transition_from_scm(
    scm: StructuralCausalModel, *,
    state: Sequence[str], action: str, next_state: Sequence[str],
) -> tuple[Transition, Distribution]: ...
```

`Mechanism.__call__(parent_values: dict[str, Tensor], noise: Tensor) -> Tensor`
(`scm/mechanisms.py:14`) and `Transition = Callable[[Tensor, object, Mapping[str, Tensor], Tensor], Tensor]`
(`scm/unrolled.py:34`) differ only by a name↔column mapping and an action broadcast. The bridge pulls
each next-state variable's fitted mechanism, maps state-tensor columns to parent names, broadcasts
the per-step action constant, and returns the fitted noise distribution for `build_unrolled_scm`'s
`process_noise_dist`.

It lives in `scm/unrolled.py`, beside the consumer whose type it satisfies, and is tested
independently of any agent — it is the unit most likely to bite. Its `action` argument is the same
variable the agent calls `treatment`; the bridge uses dynamics naming because it is a general
utility, the agent uses causal-inference naming because that is what its five siblings use.

### 3.2 Planning: MPC with random shooting

At each `act`, unroll from the current state, evaluate candidate open-loop action sequences by
Monte-Carlo rollout, play the first action of the best sequence, re-plan on the next observation.
Candidates are enumerated when `n_actions ** plan_horizon` is small and sampled otherwise.

This choice needs no policy-class machinery and no new optimizer, and — the reason it was picked —
**at `plan_horizon=1` it degenerates exactly to `argmax_a E[Y | do(A=a)]`**, so the parity check
against `BackdoorAdjustedAgent` comes from the same code path rather than a separate one. A bug in
the bridge cannot hide behind a special-cased one-step branch.

## 4. Public API

```python
agent = CausalMBRLAgent(
    n_actions=2, graph=dag, treatment="A", outcome="Y",
    model_based=True,                      # -> strategy="model_based"
    plan_horizon=5,                        # 1 = one-step (parity mode)
    state=["S"], next_state=["S_next"],    # required only when plan_horizon > 1
    n_rollouts=512,   # Monte-Carlo rollouts averaged per candidate sequence
    candidates=64,    # sampled sequences when n_actions ** plan_horizon exceeds this
    seed=0,
)
agent.fit(data)
agent.act({"S": 0.3})
agent.explain()      # fitted graph, per-node families, holdout scores
```

`ModelBasedAgent` is usable standalone with the same arguments, like every other planner.

**Argument rules, all raising rather than guessing:**

- `plan_horizon=1` needs only `treatment`/`outcome`.
- `plan_horizon>1` requires `state` and `next_state`; absent, raise naming them — without dynamics
  there is nothing to unroll.
- `horizon` (DOVI) and `model_based` together raise. `horizon` keeps its current meaning; overloading
  it based on another flag is the "behaviour depends on an argument value" smell `DESIGN.md` §3
  rejected for `fit_scm_mec`.

`explain()` reports the fitted graph, per-node mechanism families and holdout scores as the
identification basis — the honest analogue of the adjustment set the other planners report.

## 5. Gates

Two halves can fail independently, so each gets a kill criterion.

**Structure gate (kill).** Causal fit vs an L1-equivalent *wrong-structure* fit — same rows, same
fitter, same split, differing only in the graph — with policy regret scored in the true world.
PASS: the per-seed gap over 10 seeds has a 95% CI excluding 0. KILL: indistinguishable, meaning the
structure buys nothing at the policy level and the premise is wrong. This lifts sub-project 1's
oracle gate from estimand error to policy regret.

**Parity gate.** At `plan_horizon=1`, model-based action values agree with `BackdoorAdjustedAgent`
within Monte-Carlo tolerance on the same data. Cheap, and it catches a broken bridge before any
policy is trusted.

**Lookahead gate (kill for the rollout half).** On a delayed-reward chain where myopia is provably
wrong, `plan_horizon=H` beats `plan_horizon=1`. KILL: no improvement — the unrolling machinery
earned nothing, and Approach A collapses to the horizon-locked alternative (fit a time-indexed DAG
directly, §7).

**Reported, not gated:** a model-free offline learner via the d3rlpy bridge. The project's real-data
suite already established that causal methods do not reliably beat strong contenders
(`docs/causal_mbrl_agent/REAL_DATA.md`); a gate demanding superiority would be a gate designed to be
failed. Gate on what must be true; report the rest.

## 6. Testing

TDD, tests before implementation, each failing first.

- Bridge round-trip: the unrolled model reproduces the one-step SCM's transition distribution.
- MPC at `plan_horizon=1` equals `argmax_a E[Y|do(A=a)]` computed directly from the SCM.
- Shooting and exhaustive enumeration agree on a problem small enough for both.
- `plan_horizon>1` without `state`/`next_state` raises, naming them.
- `horizon` + `model_based` raises.
- Routing: `model_based=True` selects `strategy="model_based"`; every existing routing case is
  unchanged (regression over the existing table).
- `explain()` reports the fitted families and holdout scores.
- The three gates, at reduced size in CI and full size in `examples/`.

## 7. Risks

| Risk | Mitigation |
|---|---|
| The bridge is heavier than it looks | It is unit 1, tested standalone before any agent depends on it; the lookahead gate's KILL branch is the documented fallback (time-indexed DAG, horizon-locked, no bridge) |
| Random shooting too weak to show lookahead value | Enumerate exhaustively in the gate world, which is sized for it; shooting is for the general case, not for the gate |
| Model-based policy loses to model-free | Reported, not gated (§5) |
| One-step mode is "just another estimator" | True and stated: the one-step path exists as the correctness check; the capability claim rests on the horizon |
| Routing surface grows | One branch, one flag, with both conflict cases raising; regression test pins the existing table |

## 8. Files

```
src/causalrl/scm/unrolled.py            edit — transition_from_scm
src/causalrl/agents/model_based.py      new  — ModelBasedAgent (mbrl.py is 716 lines already)
src/causalrl/agents/causal_mbrl.py      edit — routing branch + explain()
src/causalrl/__init__.py                edit — lazy exports
tests/test_transition_from_scm.py       new
tests/test_model_based_agent.py         new
tests/test_causal_mbrl_routing.py       edit — new branch + regression on the existing table
examples/plan_in_model_gate.py          new  — structure + lookahead gates, full size
docs/                                   edit — tour entry, architecture map
```

## 9. What this unlocks

Sub-project 3 (active interventional discovery) needs an agent that can act inside a model belief;
this is that agent. Sub-project 2 (NCM) replaces the fitted mechanisms with an optimized family
without touching the planner, since both sides of the bridge are typed.

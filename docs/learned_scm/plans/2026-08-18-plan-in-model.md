# Plan-in-Model (`ModelBasedAgent`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `CausalMBRLAgent` fit a `StructuralCausalModel` from data and plan inside it, at one step and over a horizon.

**Architecture:** A `transition_from_scm` bridge turns a fitted one-step mechanism into the `Transition` callable `build_unrolled_scm` already consumes; a new `ModelBasedAgent` calls `fit_scm` in `fit()` and plans by model-predictive control (rollout candidate action sequences, play the first action of the best, re-plan) in `act()`; `CausalMBRLAgent` gains one routing branch. At `plan_horizon=1` the MPC path reduces to `argmax_a E[Y|do(A=a)]`, which is the parity check against `BackdoorAdjustedAgent`.

**Tech Stack:** Python 3.11+, numpy, torch (the `scm/` surface is already behind the `[torch]` extra), pytest. No new dependencies.

**Spec:** `docs/learned_scm/DESIGN_plan_in_model.md`

## Deliberately deferred

The spec's §5 lists a model-free offline-RL comparison as **reported, not gated**. It has no task
here: `d3rlpy` lives in the `[scale]` extra, which the project keeps out of CI (see
[[project-v1-1-v1-2-frontdoor-scale]] and `pyproject.toml`), so it belongs in a follow-up run
rather than in this plan's task ledger. Nothing in the plan's gates depends on it. Recording the
omission here rather than letting it vanish between spec and plan.

## Global Constraints

- Line length 100 (`ruff`, `pyproject.toml`). CI gate is `uv run ruff check .`, `uv run ruff format --check .`, `uv run pyright src`, `uv run pytest -v --cov-fail-under=90`.
- `src/causalrl/discovery.py` must stay torch-free. Nothing in this plan touches it.
- Public names are exported lazily from `src/causalrl/__init__.py`; the SCM surface sits behind the optional `[torch]` gate already implemented there.
- No new runtime dependency. `scipy` is banned in `src/` (`magames/_lp.py` docstring states the rule).
- Tests live in `tests/`, one file per unit, `test_*.py`, plain `pytest` + `numpy.testing`.
- Every task is TDD: the test is written and **watched to fail** before the implementation.
- Two scope boundaries decided during planning and enforced by loud errors, not silence:
  - **Scalar state only.** `build_unrolled_scm` passes a single `noise_t` per step, so several next-state columns would share one noise draw. `len(state) > 1` raises `NotImplementedError` naming the joint-noise extension.
  - **Reward is not a state column.** The unrolled model rolls the state chain; the fitted `outcome` mechanism is evaluated along the chain and summed.

---

### Task 1: Allow an unrolled SCM with no shared latent

A fitted one-step transition has no shared latent parameter, but `build_unrolled_scm` currently refuses an empty `latents`. Relaxing it is a prerequisite for every later task. The relaxation is backward compatible: it only removes a `ValueError`.

**Files:**
- Modify: `src/causalrl/scm/unrolled.py:99-101`
- Test: `tests/test_scm_unrolled.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `build_unrolled_scm(..., latents={})` returns an SCM whose nodes are exactly `state_0 .. state_T`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_scm_unrolled.py`:

```python
def test_unrolled_scm_without_shared_latents() -> None:
    # A fitted one-step transition has no shared latent parameter; the chain is still a valid DAG.
    def transition(state, action, latents, noise):
        return state + 1.0

    scm = build_unrolled_scm(
        transition,
        horizon=3,
        state0_dist=Normal(torch.zeros(1), torch.ones(1)),
        latents={},
    )

    assert set(scm.graph.nodes) == {"state_0", "state_1", "state_2", "state_3"}
    sample = scm.see(16, seed=0)
    np.testing.assert_allclose(
        sample["state_3"].numpy(), sample["state_0"].numpy() + 3.0, atol=1e-6
    )
```

Ensure the file's imports include `numpy as np`, `torch`, `from torch.distributions import Normal`, and `from causalrl.scm.unrolled import build_unrolled_scm`; add whichever are missing.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_scm_unrolled.py::test_unrolled_scm_without_shared_latents -v --no-cov`
Expected: FAIL with `ValueError: at least one shared latent node is required`

- [ ] **Step 3: Remove the requirement**

In `src/causalrl/scm/unrolled.py`, delete these two lines:

```python
    if not latent_names:
        raise ValueError("at least one shared latent node is required")
```

Update the `latents` parameter docstring to read:

```
    latents:
        Shared latent node(s), e.g. ``{"F": Bernoulli(0.5)}``. Each is a parent of *every*
        transition step and is therefore interveneable via ``do`` / pinnable via ``abduct``.
        May be empty, for dynamics with no shared latent parameter (a fitted transition, say).
```

- [ ] **Step 4: Run the test file to verify it passes and nothing regressed**

Run: `uv run --extra dev pytest tests/test_scm_unrolled.py -v --no-cov`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/causalrl/scm/unrolled.py tests/test_scm_unrolled.py
git commit -m "feat(scm): allow an unrolled SCM with no shared latent"
```

---

### Task 2: `transition_from_scm` — the bridge

Turns a fitted one-step SCM into the callable `build_unrolled_scm` consumes. This is the unit most likely to bite, so it is tested both directly and through the builder.

**Files:**
- Modify: `src/causalrl/scm/unrolled.py` (add the function and its export)
- Test: `tests/test_transition_from_scm.py` (new)

**Interfaces:**
- Consumes: Task 1's empty-`latents` support. `StructuralCausalModel.mechanisms: dict[str, Mechanism]`, where `Mechanism.__call__(parent_values: dict[str, Tensor], noise: Tensor) -> Tensor` (`scm/mechanisms.py:14`).
- Produces:
  ```python
  def transition_from_scm(
      scm: StructuralCausalModel, *,
      state: Sequence[str], action: str, next_state: Sequence[str],
  ) -> Transition: ...
  ```
  Later tasks call it as `transition_from_scm(scm, state=["S"], action="A", next_state=["S_next"])`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_transition_from_scm.py`:

```python
"""The fitted-mechanism -> Transition bridge (plan: sub-project 4, plan-in-model)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.distributions import Normal

from causalrl.scm.graph import CausalGraph
from causalrl.scm.unrolled import build_unrolled_scm, transition_from_scm
from causalrl.scm.fit import fit_scm


def _linear_dynamics_data(n: int = 4000, seed: int = 0) -> dict[str, np.ndarray]:
    """S_next = 0.5*S + 2.0*A + noise, with A randomized so the fit is unconfounded."""
    rng = np.random.default_rng(seed)
    s = rng.normal(0.0, 1.0, size=n)
    a = rng.integers(0, 2, size=n)
    s_next = 0.5 * s + 2.0 * a + rng.normal(0.0, 0.1, size=n)
    return {"S": s, "A": a, "S_next": s_next}


def _fit() -> object:
    graph = CausalGraph(directed_edges=[("S", "S_next"), ("A", "S_next")])
    return fit_scm(_linear_dynamics_data(), graph=graph, seed=0)


def test_transition_reproduces_the_fitted_mechanism() -> None:
    scm = _fit()
    transition = transition_from_scm(scm, state=["S"], action="A", next_state=["S_next"])

    state_t = torch.tensor([[0.0], [1.0], [2.0]])
    noise = torch.zeros(3)
    out = transition(state_t, 1, {}, noise)

    assert out.shape == (3, 1)
    # 0.5*S + 2.0*1 at zero noise
    np.testing.assert_allclose(out[:, 0].numpy(), [2.0, 2.5, 3.0], atol=0.15)


def test_transition_responds_to_the_action() -> None:
    scm = _fit()
    transition = transition_from_scm(scm, state=["S"], action="A", next_state=["S_next"])

    state_t = torch.zeros((3, 1))
    noise = torch.zeros(3)
    at_zero = transition(state_t, 0, {}, noise)[:, 0]
    at_one = transition(state_t, 1, {}, noise)[:, 0]

    np.testing.assert_allclose((at_one - at_zero).numpy(), [2.0, 2.0, 2.0], atol=0.15)


def test_bridge_composes_with_build_unrolled_scm() -> None:
    scm = _fit()
    transition = transition_from_scm(scm, state=["S"], action="A", next_state=["S_next"])

    unrolled = build_unrolled_scm(
        transition,
        horizon=2,
        state0_dist=Normal(torch.zeros(1), torch.tensor([1e-6])),
        latents={},
        actions=[1, 1],
    )

    sample = unrolled.see(2000, seed=0)
    # From ~0: step 1 -> ~2.0, step 2 -> 0.5*2.0 + 2.0 = ~3.0
    assert sample["state_1"].mean().item() == pytest.approx(2.0, abs=0.15)
    assert sample["state_2"].mean().item() == pytest.approx(3.0, abs=0.2)


def test_multi_dimensional_state_is_refused() -> None:
    scm = _fit()
    with pytest.raises(NotImplementedError, match="scalar state"):
        transition_from_scm(scm, state=["S", "S2"], action="A", next_state=["S_next", "S2_next"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --extra dev pytest tests/test_transition_from_scm.py -v --no-cov`
Expected: FAIL at import — `ImportError: cannot import name 'transition_from_scm'`

- [ ] **Step 3: Implement the bridge**

Add to `src/causalrl/scm/unrolled.py`, after the `Transition` type alias:

```python
def transition_from_scm(
    scm: StructuralCausalModel,
    *,
    state: Sequence[str],
    action: str,
    next_state: Sequence[str],
) -> Transition:
    """Adapt a fitted one-step SCM into the :data:`Transition` callable this module consumes.

    ``state[i]`` names the variable in column ``i`` of the state tensor and ``next_state[i]`` the
    variable whose fitted mechanism produces it. ``action`` names the treatment variable; the
    per-step action constant is broadcast to every row.

    Scalar state only: :func:`build_unrolled_scm` supplies one ``noise_t`` per step, so several
    produced columns would share a single noise draw. Multi-dimensional state needs a joint
    process-noise distribution and is refused here rather than silently correlated.
    """
    if len(state) != len(next_state):
        raise ValueError(
            f"state and next_state must correspond positionally: {list(state)} vs {list(next_state)}"
        )
    if len(state) != 1:
        raise NotImplementedError(
            "transition_from_scm supports scalar state only (one state variable); "
            f"got {list(state)}. Multi-dimensional state needs a joint process-noise distribution."
        )
    missing = [name for name in next_state if name not in scm.mechanisms]
    if missing:
        raise KeyError(f"fitted model has no mechanism for {missing}")

    state_name, next_name = state[0], next_state[0]
    mechanism = scm.mechanisms[next_name]

    def transition(
        state_t: Tensor, action_t: object, latents: Mapping[str, Tensor], noise_t: Tensor
    ) -> Tensor:
        column = state_t[:, 0]
        parent_values = {
            state_name: column,
            action: torch.full_like(column, float(action_t)),  # type: ignore[arg-type]
        }
        produced = mechanism(parent_values, noise_t)
        return produced.reshape(-1, 1)

    return transition
```

Add `"transition_from_scm"` to the module's `__all__` if it defines one; otherwise no export change is needed here.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --extra dev pytest tests/test_transition_from_scm.py -v --no-cov`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/causalrl/scm/unrolled.py tests/test_transition_from_scm.py
git commit -m "feat(scm): bridge a fitted mechanism into an unrolled transition"
```

---

### Task 3: `ModelBasedAgent` — fit and one-step planning

The agent learns the model and plans at `plan_horizon=1`. This is the mode with a ground truth to check against, so it lands before rollouts.

**Files:**
- Create: `src/causalrl/agents/model_based.py`
- Test: `tests/test_model_based_agent.py` (new)

**Interfaces:**
- Consumes: `fit_scm(data, *, graph, families=None, holdout=0.2, seed=0) -> StructuralCausalModel`; `scm.do(interventions) -> StructuralCausalModel`; `scm.see(n, *, seed=None) -> dict[str, Tensor]`.
- Produces:
  ```python
  class ModelBasedAgent:
      def __init__(self, n_actions: int, *, graph: CausalGraph, treatment: str = "A",
                   outcome: str = "Y", plan_horizon: int = 1,
                   state: Sequence[str] | None = None, next_state: Sequence[str] | None = None,
                   n_rollouts: int = 512, candidates: int = 64, seed: int = 0) -> None: ...
      def fit(self, data: Mapping[str, np.ndarray]) -> ModelBasedAgent: ...
      def act(self, observation: dict[str, Any]) -> int: ...
      scm: StructuralCausalModel | None
      fit_report: FitReport | None
      values: list[float]      # per-action value at the last act()
  ```

- [ ] **Step 1: Write the failing test**

Create `tests/test_model_based_agent.py`:

```python
"""Planning inside a fitted SCM (plan: sub-project 4, plan-in-model)."""

from __future__ import annotations

import numpy as np
import pytest

from causalrl.agents.model_based import ModelBasedAgent
from causalrl.envs.suite.simpson_bandit import SimpsonBandit


def _simpson_data(n: int = 20_000, seed: int = 0) -> dict[str, np.ndarray]:
    return SimpsonBandit(seed=seed).sample(n, seed=seed)


def test_one_step_planning_recovers_the_interventional_optimum() -> None:
    # SimpsonBandit: E[Y|do(A=1)] = 0.50 > E[Y|do(A=0)] = 0.40, while the naive marginal reverses.
    env = SimpsonBandit(seed=0)
    agent = ModelBasedAgent(n_actions=2, graph=env.graph, treatment="A", outcome="Y", seed=0)
    agent.fit(_simpson_data())

    assert agent.act({"Z": 0}) in (0, 1)
    assert int(np.argmax(agent.values)) == 1
    assert agent.values[1] == pytest.approx(0.50, abs=0.05)
    assert agent.values[0] == pytest.approx(0.40, abs=0.05)


def test_fit_records_provenance_and_report() -> None:
    env = SimpsonBandit(seed=0)
    agent = ModelBasedAgent(n_actions=2, graph=env.graph, seed=0).fit(_simpson_data())

    assert agent.scm is not None
    assert agent.scm.provenance == "fitted"
    assert agent.fit_report is not None
    assert {node.node for node in agent.fit_report.nodes} == {"Z", "A", "Y"}


def test_act_before_fit_raises() -> None:
    env = SimpsonBandit(seed=0)
    agent = ModelBasedAgent(n_actions=2, graph=env.graph)
    with pytest.raises(RuntimeError, match="fit"):
        agent.act({"Z": 0})


def test_multi_step_requires_state_and_next_state() -> None:
    env = SimpsonBandit(seed=0)
    with pytest.raises(ValueError, match="state.*next_state"):
        ModelBasedAgent(n_actions=2, graph=env.graph, plan_horizon=3)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --extra dev pytest tests/test_model_based_agent.py -v --no-cov`
Expected: FAIL at import — `ModuleNotFoundError: No module named 'causalrl.agents.model_based'`

- [ ] **Step 3: Implement fit and one-step planning**

Create `src/causalrl/agents/model_based.py`:

```python
"""Plan inside a *learned* SCM: fit the world model, then act in it.

Every other planner in :mod:`causalrl.agents.mbrl` reads an adjusted-value table straight off the
data. This one fits a :class:`~causalrl.scm.scm.StructuralCausalModel` with
:func:`~causalrl.scm.fit.fit_scm` and plans inside it, which is what makes the model-based half of
`CausalMBRLAgent` literal rather than nominal.

Planning is model-predictive control: score candidate action sequences by Monte-Carlo rollout in
the model, play the first action of the best one, re-plan on the next observation. At
``plan_horizon=1`` that reduces exactly to ``argmax_a E[Y | do(A=a)]``, so the one-step mode is
checkable against the back-door planner without a separate code path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from causalrl.scm.fit import fit_scm

if TYPE_CHECKING:  # pragma: no cover - typing only
    from causalrl.scm.fit import FitReport
    from causalrl.scm.graph import CausalGraph
    from causalrl.scm.scm import StructuralCausalModel

__all__ = ["ModelBasedAgent"]


class ModelBasedAgent:
    """Fit an SCM from offline data and plan in it.

    ``plan_horizon=1`` values each action by ``E[outcome | do(treatment=a)]`` under the fitted
    model. ``plan_horizon>1`` additionally requires ``state``/``next_state`` — the one-step
    dynamics to unroll — and plans by rollout (Task 4).
    """

    def __init__(
        self,
        n_actions: int,
        *,
        graph: CausalGraph,
        treatment: str = "A",
        outcome: str = "Y",
        plan_horizon: int = 1,
        state: Sequence[str] | None = None,
        next_state: Sequence[str] | None = None,
        n_rollouts: int = 512,
        candidates: int = 64,
        seed: int = 0,
    ) -> None:
        if plan_horizon < 1:
            raise ValueError(f"plan_horizon must be >= 1, got {plan_horizon}")
        if plan_horizon > 1 and (state is None or next_state is None):
            raise ValueError(
                "plan_horizon > 1 requires state and next_state (the one-step dynamics to "
                "unroll); without them there is nothing to roll forward"
            )
        self.n_actions = n_actions
        self.graph = graph
        self.treatment = treatment
        self.outcome = outcome
        self.plan_horizon = plan_horizon
        self.state = tuple(state or ())
        self.next_state = tuple(next_state or ())
        self.n_rollouts = n_rollouts
        self.candidates = candidates
        self.seed = seed
        self.scm: StructuralCausalModel | None = None
        self.fit_report: FitReport | None = None
        self.values: list[float] = [0.0] * n_actions

    def fit(self, data: Mapping[str, np.ndarray]) -> ModelBasedAgent:
        """Learn the world model from offline data."""
        self.scm = fit_scm(data, graph=self.graph, seed=self.seed)
        self.fit_report = self.scm.fit_report
        return self

    def _require_model(self) -> StructuralCausalModel:
        if self.scm is None:
            raise RuntimeError("call fit(data) before act(): there is no model to plan in")
        return self.scm

    def _one_step_value(self, action: int) -> float:
        scm = self._require_model()
        sample = scm.do({self.treatment: action}).see(self.n_rollouts, seed=self.seed)
        return float(sample[self.outcome].float().mean().item())

    def act(self, observation: dict[str, Any]) -> int:
        """Plan in the fitted model and return the action to play."""
        self._require_model()
        self.values = [self._one_step_value(a) for a in range(self.n_actions)]
        return int(np.argmax(np.asarray(self.values)))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --extra dev pytest tests/test_model_based_agent.py -v --no-cov`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/causalrl/agents/model_based.py tests/test_model_based_agent.py
git commit -m "feat(agents): ModelBasedAgent fits an SCM and plans one step in it"
```

---

### Task 4: Rollout planning (MPC) for `plan_horizon > 1`

**Files:**
- Modify: `src/causalrl/agents/model_based.py`
- Test: `tests/test_model_based_agent.py`

**Interfaces:**
- Consumes: `transition_from_scm` (Task 2); `build_unrolled_scm(transition, horizon, *, state0_dist, latents, actions=None, process_noise_dist=None)` (Task 1's empty-latents form).
- Produces: `ModelBasedAgent._candidate_sequences() -> list[tuple[int, ...]]` and `_sequence_value(seq, start) -> float`, both used by `act()` when `plan_horizon > 1`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_model_based_agent.py`:

```python
from causalrl.scm.graph import CausalGraph


def _delayed_reward_data(n: int = 20_000, seed: int = 0) -> dict[str, np.ndarray]:
    """Investment world: A=1 costs now (-0.1 at S=0) and pays 1.0 per step once S=1.

    S_next = A, so a myopic planner at S=0 prefers A=0 (0.0 > -0.1) and never reaches the paying
    state; a planner that looks two steps ahead takes the cost.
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


def _delayed_reward_graph() -> CausalGraph:
    return CausalGraph(
        directed_edges=[("S", "S_next"), ("A", "S_next"), ("S", "Y"), ("A", "Y")]
    )


def _delayed_agent(plan_horizon: int) -> ModelBasedAgent:
    return ModelBasedAgent(
        n_actions=2,
        graph=_delayed_reward_graph(),
        treatment="A",
        outcome="Y",
        plan_horizon=plan_horizon,
        state=["S"],
        next_state=["S_next"],
        n_rollouts=256,
        seed=0,
    ).fit(_delayed_reward_data())


def test_lookahead_takes_the_investment_that_myopia_refuses() -> None:
    assert _delayed_agent(plan_horizon=1).act({"S": 0.0}) == 0
    assert _delayed_agent(plan_horizon=3).act({"S": 0.0}) == 1


def test_horizon_one_mpc_matches_the_one_step_values() -> None:
    # The design's central correctness claim: MPC at horizon 1 IS argmax E[Y|do(a)].
    agent = _delayed_agent(plan_horizon=1)
    agent.act({"S": 0.0})
    myopic = list(agent.values)
    assert myopic[0] == pytest.approx(0.0, abs=0.02)
    assert myopic[1] == pytest.approx(-0.1, abs=0.02)


def test_shooting_agrees_with_enumeration() -> None:
    enumerated = _delayed_agent(plan_horizon=3)
    enumerated.candidates = 10_000  # 2**3 = 8 <= candidates -> exhaustive
    sampled = _delayed_agent(plan_horizon=3)
    sampled.candidates = 4  # forces random shooting
    assert enumerated.act({"S": 0.0}) == sampled.act({"S": 0.0})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --extra dev pytest tests/test_model_based_agent.py -k "lookahead or shooting or horizon_one" -v --no-cov`
Expected: FAIL — `test_lookahead_takes_the_investment_that_myopia_refuses` asserts `1` but gets `0`, because `act()` still ignores `plan_horizon`.

- [ ] **Step 3: Implement MPC**

In `src/causalrl/agents/model_based.py`, add the imports:

```python
from itertools import product

import torch
from torch.distributions import Normal

from causalrl.scm.unrolled import build_unrolled_scm, transition_from_scm
```

Add these methods to `ModelBasedAgent`:

```python
    def _candidate_sequences(self) -> list[tuple[int, ...]]:
        """All action sequences when the tree is small, a random sample otherwise."""
        total = self.n_actions**self.plan_horizon
        if total <= self.candidates:
            return list(product(range(self.n_actions), repeat=self.plan_horizon))
        rng = np.random.default_rng(self.seed)
        drawn = rng.integers(0, self.n_actions, size=(self.candidates, self.plan_horizon))
        return [tuple(int(a) for a in row) for row in drawn]

    def _sequence_value(self, sequence: Sequence[int], start: float) -> float:
        """Expected summed outcome of playing ``sequence`` from ``start`` in the fitted model."""
        scm = self._require_model()
        transition = transition_from_scm(
            scm, state=self.state, action=self.treatment, next_state=self.next_state
        )
        unrolled = build_unrolled_scm(
            transition,
            horizon=self.plan_horizon,
            state0_dist=Normal(torch.tensor([start]), torch.tensor([1e-6])),
            latents={},
            actions=list(sequence),
        )
        chain = unrolled.see(self.n_rollouts, seed=self.seed)
        reward = scm.mechanisms[self.outcome]
        total = 0.0
        for step, action in enumerate(sequence):
            states = chain[f"state_{step}"].reshape(-1)
            parent_values = {
                self.state[0]: states,
                self.treatment: torch.full_like(states, float(action)),
            }
            total += float(reward(parent_values, torch.zeros_like(states)).float().mean().item())
        return total
```

Replace `act` with:

```python
    def act(self, observation: dict[str, Any]) -> int:
        """Plan in the fitted model and return the action to play.

        At ``plan_horizon=1`` this is ``argmax_a E[outcome | do(treatment=a)]``. Beyond it, MPC:
        score candidate action sequences by rollout, play the first action of the best one.
        """
        self._require_model()
        if self.plan_horizon == 1:
            self.values = [self._one_step_value(a) for a in range(self.n_actions)]
            return int(np.argmax(np.asarray(self.values)))

        start = float(observation[self.state[0]])
        best_by_action: dict[int, float] = {}
        for sequence in self._candidate_sequences():
            value = self._sequence_value(sequence, start)
            head = sequence[0]
            if head not in best_by_action or value > best_by_action[head]:
                best_by_action[head] = value
        self.values = [best_by_action.get(a, float("-inf")) for a in range(self.n_actions)]
        return int(np.argmax(np.asarray(self.values)))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --extra dev pytest tests/test_model_based_agent.py -v --no-cov`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/causalrl/agents/model_based.py tests/test_model_based_agent.py
git commit -m "feat(agents): MPC rollout planning in the learned model"
```

---

### Task 5: `CausalMBRLAgent` routing branch

**Files:**
- Modify: `src/causalrl/agents/causal_mbrl.py:49-110` (constructor) and `:173-185` (`explain`)
- Test: `tests/test_causal_mbrl_agent.py`

**Interfaces:**
- Consumes: `ModelBasedAgent` (Tasks 3–4).
- Produces: `CausalMBRLAgent(..., model_based=True)` sets `strategy == "model_based"`; `explain()` includes `families=` and `holdout=`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_causal_mbrl_agent.py`:

```python
def test_model_based_branch_routes_and_plans() -> None:
    from causalrl.envs.suite.simpson_bandit import SimpsonBandit

    env = SimpsonBandit(seed=0)
    agent = CausalMBRLAgent(
        n_actions=2, graph=env.graph, treatment="A", outcome="Y", model_based=True, seed=0
    )
    assert agent.strategy == "model_based"

    agent.fit(env.sample(20_000, seed=0))
    assert agent.act({"Z": 0}) in (0, 1)
    assert "strategy=model_based" in agent.explain()
    assert "families=" in agent.explain()
    assert "min_holdout_score=" in agent.explain()


def test_model_based_and_horizon_together_raise() -> None:
    from causalrl.envs.suite.simpson_bandit import SimpsonBandit

    env = SimpsonBandit(seed=0)
    with pytest.raises(ValueError, match="model_based"):
        CausalMBRLAgent(
            n_actions=2, graph=env.graph, model_based=True, horizon=3, n_states=2
        )


def test_existing_routing_is_unchanged_by_the_new_branch() -> None:
    from causalrl.envs.suite.simpson_bandit import SimpsonBandit

    env = SimpsonBandit(seed=0)
    assert CausalMBRLAgent(n_actions=2, graph=env.graph).strategy == "backdoor"
    assert (
        CausalMBRLAgent(n_actions=2, graph=env.graph, covariates=["Z"]).strategy == "g_formula"
    )
    assert (
        CausalMBRLAgent(n_actions=2, graph=env.graph, continuous_confounder=True).strategy
        == "function_approx"
    )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --extra dev pytest tests/test_causal_mbrl_agent.py -k model_based -v --no-cov`
Expected: FAIL — `TypeError: __init__() got an unexpected keyword argument 'model_based'`

- [ ] **Step 3: Add the branch**

In `src/causalrl/agents/causal_mbrl.py`, add these parameters to `__init__` after `n_states`:

```python
        model_based: bool = False,
        plan_horizon: int = 1,
        state: Sequence[str] | None = None,
        next_state: Sequence[str] | None = None,
```

Immediately after `self._planner: Any`, insert the conflict check and the branch, so it is tested **before** the `horizon` branch:

```python
        if model_based and horizon is not None:
            raise ValueError(
                "model_based=True and horizon= select different planners; horizon= is the "
                "sequential (DOVI) branch. Use plan_horizon= for model-based planning depth."
            )
        if model_based:
            if graph is None:
                raise ValueError("model_based mode requires a graph")
            self.strategy = "model_based"
            from causalrl.agents.model_based import ModelBasedAgent

            self._planner = ModelBasedAgent(
                n_actions,
                graph=graph,
                treatment=treatment,
                outcome=outcome,
                plan_horizon=plan_horizon,
                state=state,
                next_state=next_state,
                seed=seed,
            )
        elif horizon is not None:
            ...  # existing branch continues unchanged, with `if` changed to `elif` above
```

Note: the existing `if horizon is not None:` becomes `elif horizon is not None:`.

In `explain`, before the final `return`, add:

```python
        if self.strategy == "model_based":
            report = getattr(self._planner, "fit_report", None)
            if report is not None:
                families = sorted({node.family for node in report.nodes})
                worst = min(node.holdout_score for node in report.nodes)
                parts.append("families={" + ", ".join(families) + "}")
                parts.append(f"min_holdout_score={worst:.3f}")
                parts.append(f"n_samples={report.n_samples}")
```

- [ ] **Step 4: Run the whole front-door test file**

Run: `uv run --extra dev pytest tests/test_causal_mbrl_agent.py -v --no-cov`
Expected: all PASS, including every pre-existing routing test

- [ ] **Step 5: Commit**

```bash
git add src/causalrl/agents/causal_mbrl.py tests/test_causal_mbrl_agent.py
git commit -m "feat(agents): route CausalMBRLAgent to the model-based planner"
```

---

### Task 6: Top-level exports

**Files:**
- Modify: `src/causalrl/__init__.py`
- Test: `tests/test_model_based_agent.py`

**Interfaces:**
- Produces: `from causalrl import ModelBasedAgent, transition_from_scm`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_model_based_agent.py`:

```python
def test_top_level_exports() -> None:
    import causalrl

    assert causalrl.ModelBasedAgent is ModelBasedAgent
    assert callable(causalrl.transition_from_scm)
    assert "ModelBasedAgent" in causalrl.__all__
    assert "transition_from_scm" in causalrl.__all__
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_model_based_agent.py::test_top_level_exports -v --no-cov`
Expected: FAIL with `AttributeError: module 'causalrl' has no attribute 'ModelBasedAgent'`

- [ ] **Step 3: Add the lazy exports**

In `src/causalrl/__init__.py`, add two entries to the lazy-import mapping that already holds
`"fit_scm": ("causalrl.scm.fit", "fit_scm")` (around line 389), keeping alphabetical order:

```python
    "ModelBasedAgent": ("causalrl.agents.model_based", "ModelBasedAgent"),
    "transition_from_scm": ("causalrl.scm.unrolled", "transition_from_scm"),
```

`transition_from_scm` lives in the SCM surface, so add it to the torch-gated name tuple that
already lists `"build_unrolled_scm"` (around line 521), again alphabetically. `ModelBasedAgent`
imports `causalrl.scm.fit` at call time, so it belongs in the same gated tuple. Add both names to
`__all__`, keeping it sorted.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run --extra dev pytest tests/test_model_based_agent.py::test_top_level_exports -v --no-cov`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/causalrl/__init__.py tests/test_model_based_agent.py
git commit -m "feat: export ModelBasedAgent and transition_from_scm"
```

---

### Task 7: Parity gate — one-step values match the back-door planner

**Files:**
- Test: `tests/test_model_based_agent.py`

**Interfaces:**
- Consumes: `BackdoorAdjustedAgent(n_actions, *, graph, treatment="A", outcome="Y")` with `.fit(data)` and `.values: list[float]` (`agents/mbrl.py:249`).

- [ ] **Step 1: Write the failing test**

Append to `tests/test_model_based_agent.py`:

```python
def test_one_step_values_agree_with_the_backdoor_planner() -> None:
    from causalrl.agents.mbrl import BackdoorAdjustedAgent

    env = SimpsonBandit(seed=0)
    data = env.sample(40_000, seed=1)

    model_based = ModelBasedAgent(
        n_actions=2, graph=env.graph, n_rollouts=20_000, seed=0
    ).fit(data)
    model_based.act({"Z": 0})

    backdoor = BackdoorAdjustedAgent(2, graph=env.graph)
    backdoor.fit(data)

    # Two routes to E[Y|do(A=a)]: adjustment on the table vs rollout in the fitted model.
    np.testing.assert_allclose(model_based.values, backdoor.values, atol=0.03)
```

- [ ] **Step 2: Run test to verify it fails or passes for the right reason**

Run: `uv run --extra dev pytest tests/test_model_based_agent.py::test_one_step_values_agree_with_the_backdoor_planner -v --no-cov`
Expected: PASS if Tasks 3–4 are correct. **If it FAILS, do not loosen `atol`** — a disagreement here means the bridge or the fit is wrong, and the tolerance is the gate. Investigate with `superpowers:systematic-debugging`.

- [ ] **Step 3: Commit**

```bash
git add tests/test_model_based_agent.py
git commit -m "test(agents): parity gate against the back-door planner"
```

---

### Task 8: Structure kill gate

Causal fit vs an L1-equivalent wrong-structure fit, scored by policy regret in the true world.

**Files:**
- Create: `examples/plan_in_model_gate.py`
- Test: `tests/test_plan_in_model_gate.py` (new, reduced size for CI)

**Interfaces:**
- Consumes: `ModelBasedAgent`; `SimpsonBandit.sample`, `.sample_do`.
- Produces: `run_structure_gate(n_seeds: int = 10, n: int = 20_000) -> dict[str, float]` with keys `causal_regret`, `wrong_structure_regret`, `gap_mean`, `gap_ci_low`, `gap_ci_high`, `passed`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_plan_in_model_gate.py`:

```python
"""Structure kill gate at CI size (plan: sub-project 4, plan-in-model)."""

from __future__ import annotations

from examples.plan_in_model_gate import run_structure_gate


def test_structure_gate_passes_at_reduced_size() -> None:
    result = run_structure_gate(n_seeds=3, n=8_000)
    assert result["causal_regret"] < result["wrong_structure_regret"]
    assert result["gap_ci_low"] > 0.0
    assert result["passed"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_plan_in_model_gate.py -v --no-cov`
Expected: FAIL — `ModuleNotFoundError: No module named 'examples.plan_in_model_gate'`

- [ ] **Step 3: Write the gate**

Create `examples/plan_in_model_gate.py`:

```python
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
```

- [ ] **Step 4: Run the test and the full gate**

Run: `uv run --extra dev pytest tests/test_plan_in_model_gate.py -v --no-cov`
Expected: PASS

Run: `uv run python examples/plan_in_model_gate.py`
Expected: a line ending `passed=True`. **If `passed=False`, stop and report** — that is the documented KILL for the sub-project's premise, not a bug to tune away.

- [ ] **Step 5: Commit**

```bash
git add examples/plan_in_model_gate.py tests/test_plan_in_model_gate.py
git commit -m "test(gate): structure kill gate for plan-in-model"
```

---

### Task 9: Lookahead kill gate

**Files:**
- Modify: `examples/plan_in_model_gate.py`
- Test: `tests/test_plan_in_model_gate.py`

**Interfaces:**
- Produces: `run_lookahead_gate(n: int = 20_000, horizon: int = 3) -> dict[str, float]` with keys `myopic_return`, `lookahead_return`, `passed`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_plan_in_model_gate.py`:

```python
from examples.plan_in_model_gate import run_lookahead_gate


def test_lookahead_gate_passes_at_reduced_size() -> None:
    result = run_lookahead_gate(n=8_000, horizon=3)
    assert result["lookahead_return"] > result["myopic_return"]
    assert result["passed"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --extra dev pytest tests/test_plan_in_model_gate.py::test_lookahead_gate_passes_at_reduced_size -v --no-cov`
Expected: FAIL — `ImportError: cannot import name 'run_lookahead_gate'`

- [ ] **Step 3: Write the gate**

Append to `examples/plan_in_model_gate.py`:

```python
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
    graph = CausalGraph(
        directed_edges=[("S", "S_next"), ("A", "S_next"), ("S", "Y"), ("A", "Y")]
    )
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
```

Extend the `__main__` block to print the lookahead line too:

```python
    look = run_lookahead_gate()
    print(
        f"myopic={look['myopic_return']:+.3f}  lookahead={look['lookahead_return']:+.3f}  "
        f"passed={look['passed']}"
    )
```

- [ ] **Step 4: Run the test and the gate**

Run: `uv run --extra dev pytest tests/test_plan_in_model_gate.py -v --no-cov`
Expected: PASS

Run: `uv run python examples/plan_in_model_gate.py`
Expected: both lines end `passed=True`. **If the lookahead line reports `passed=False`, stop and report** — that is the documented KILL for the rollout half, and the fallback is the horizon-locked time-indexed fit (spec §7).

- [ ] **Step 5: Commit**

```bash
git add examples/plan_in_model_gate.py tests/test_plan_in_model_gate.py
git commit -m "test(gate): lookahead kill gate for the rollout half"
```

---

### Task 10: Documentation and the CI gates

**Files:**
- Modify: `docs/tour.md`, `docs/architecture-map.md`, `docs/learned_scm/PROGRESS.md`
- Verify: whole repo

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Add the tour entry**

In `docs/tour.md`, follow the existing section format and add a `ModelBasedAgent` entry showing fit → act at `plan_horizon=1` and at `plan_horizon=3`, using the two worlds from Tasks 3 and 4. Copy the runnable snippet from `examples/plan_in_model_gate.py` rather than inventing a third world.

- [ ] **Step 2: Update the architecture map**

In `docs/architecture-map.md`, add `agents/model_based.py` and the `transition_from_scm` seam in `scm/unrolled.py`, following the file's existing table format.

- [ ] **Step 3: Record the outcome**

In `docs/learned_scm/PROGRESS.md`, add a sub-project 4 section with a status table mirroring sub-project 1's, and paste the two gate result lines verbatim from the run in Task 9.

- [ ] **Step 4: Run the exact CI gates**

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright src
uv run --extra dev pytest -q
```

Expected: `All checks passed!`, `N files already formatted`, `0 errors`, and a green suite. Fix anything that fails before committing. Do not claim green without the output in front of you.

- [ ] **Step 5: Commit**

```bash
git add docs/
git commit -m "docs: plan-in-model tour entry, architecture map, progress"
```

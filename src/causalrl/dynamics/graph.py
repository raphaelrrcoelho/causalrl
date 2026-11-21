"""The causal graph of a factored MDP's one-step dynamics, and how to learn it from transitions.

A :class:`DynamicsGraph` is bipartite: **inputs** are the state coordinates and action nodes at time
``t``; **outputs** are the next-state coordinates ``s'_k`` and the reward. ``parents[out]`` lists
the inputs the output's mechanism reads. That is the two-slice dynamic Bayesian network of a
factored MDP (Boutilier, Dearden & Goldszmidt, IJCAI 1995), and it is the object both halves of
:mod:`causalrl.dynamics` and :mod:`causalrl.augment` run on -- the state partition reads ancestry
through it, the augmentation reads independence from it.

:func:`learn_dynamics_graph` recovers it with one conditional-independence test per
``(input, output)`` pair, conditioning on every other input (see :mod:`.independence` for why that
suffices). The assumptions are the usual ones and they are stated on the result, not buried:

* **no instantaneous effects** -- ``s'_j`` does not cause ``s'_k`` within a step;
* **causal sufficiency** -- no hidden common cause of an input and an output;
* **faithfulness** -- a real edge leaves a detectable dependence at this sample size;
* **stationarity** -- one graph for every ``t``.

The default is ``alpha = 0.05`` **Bonferroni-corrected** over the candidate edges. A graph over
``d`` state coordinates runs about ``d**2`` tests; uncorrected, a handful of spurious edges is the
expected outcome, and each one can pull an irrelevant coordinate into the state abstraction.
Bonferroni bounds the chance of *any* false edge by ``alpha``. The cost is power -- a weak real edge
can be missed, which for an abstraction means dropping a coordinate that was needed -- so pin edges
you know with ``known``, read the per-edge p-values on :attr:`DynamicsGraph.tests`, or pass
``correction="none"`` to lean the other way.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from causalrl.dynamics.independence import EdgeTestResult, gcm_test, partial_f_test
from causalrl.dynamics.transitions import FactoredTransitions
from causalrl.graphs.causal_graph import CausalGraph

__all__ = ["REWARD", "DynamicsGraph", "EdgeTest", "learn_dynamics_graph"]

REWARD = "reward"

FloatArray = NDArray[np.float64]

ASSUMPTIONS = (
    "no instantaneous effects within a step",
    "causal sufficiency (no hidden common cause of an input and an output)",
    "faithfulness at this sample size",
    "stationary dynamics (one graph for every t)",
)


def next_name(state: str) -> str:
    """The output-node name of a state coordinate at ``t + 1``."""
    return f"{state}'"


def _as_output(key: str) -> str:
    """``"reward"`` and ``"x'"`` are outputs already; a bare state name means its ``t + 1`` copy."""
    return key if key == REWARD or key.endswith("'") else next_name(key)


@dataclass(frozen=True)
class EdgeTest:
    """The evidence for one candidate edge ``source -> target``."""

    source: str
    target: str
    statistic: float
    p_value: float
    present: bool


@dataclass(frozen=True)
class DynamicsGraph:
    """Which inputs at ``t`` each output at ``t + 1`` depends on.

    Outputs are named ``"<state>'"`` for next-state coordinates and ``"reward"``. Construct one
    directly with :meth:`from_parents` when the structure is known, or learn it with
    :func:`learn_dynamics_graph`; either way every consumer reads only ``parents``.
    """

    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    parents: Mapping[str, frozenset[str]]
    tests: tuple[EdgeTest, ...] = ()
    assumptions: tuple[str, ...] = ASSUMPTIONS
    method: str = "given"
    alpha: float | None = None
    n: int | None = None

    def __post_init__(self) -> None:
        inputs = {*self.state_names, *self.action_names}
        expected = {*(next_name(s) for s in self.state_names), REWARD}
        if set(self.parents) != expected:
            missing = sorted(expected - set(self.parents))
            extra = sorted(set(self.parents) - expected)
            raise ValueError(f"parents must cover every output; missing {missing}, extra {extra}")
        for out, pa in self.parents.items():
            unknown = sorted(set(pa) - inputs)
            if unknown:
                raise ValueError(f"parents of {out!r} name unknown inputs {unknown}")
        object.__setattr__(
            self, "parents", {k: frozenset(v) for k, v in sorted(self.parents.items())}
        )

    @classmethod
    def from_parents(
        cls,
        state_names: Sequence[str],
        action_names: Sequence[str],
        parents: Mapping[str, Sequence[str]],
    ) -> DynamicsGraph:
        """A known graph. ``parents`` is keyed by state name (meaning its ``t + 1`` copy) or
        ``"reward"``; a key left out has no parents."""
        full: dict[str, frozenset[str]] = {next_name(s): frozenset() for s in state_names}
        full[REWARD] = frozenset()
        for key, pa in parents.items():
            out = _as_output(key)
            if out not in full:
                raise ValueError(f"unknown output {key!r}")
            full[out] = frozenset(pa)
        return cls(tuple(state_names), tuple(action_names), full)

    # ------------------------------------------------------------------ queries

    @property
    def outputs(self) -> tuple[str, ...]:
        return (*(next_name(s) for s in self.state_names), REWARD)

    @property
    def inputs(self) -> tuple[str, ...]:
        return (*self.state_names, *self.action_names)

    def parents_of(self, output: str) -> frozenset[str]:
        """Parents of an output; a bare state name means its ``t + 1`` copy."""
        return self.parents[_as_output(output)]

    def state_parents(self, output: str) -> frozenset[str]:
        return self.parents_of(output) & set(self.state_names)

    def edges(self) -> list[tuple[str, str]]:
        return [(p, out) for out in self.outputs for p in sorted(self.parents[out])]

    def to_causal_graph(self) -> CausalGraph:
        """The two-slice DBN as a :class:`~causalrl.graphs.CausalGraph` (inputs, then outputs)."""
        return CausalGraph(self.edges(), nodes=[*self.inputs, *self.outputs])

    def summary(self) -> str:
        lines = [f"DynamicsGraph(method={self.method}, n={self.n}, alpha={self.alpha})"]
        for out in self.outputs:
            pa = ", ".join(sorted(self.parents[out])) or "(none)"
            lines.append(f"  {out:>12} <- {pa}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _columns(data: FactoredTransitions) -> dict[str, FloatArray]:
    cols: dict[str, FloatArray] = {
        name: data.states[:, i : i + 1] for i, name in enumerate(data.state_names)
    }
    design = data.action_design()
    if data.discrete:
        # Drop one level: the reference category is absorbed by the intercept.
        cols[data.action_names[0]] = design[:, 1:]
    else:
        for j, name in enumerate(data.action_names):
            cols[name] = design[:, j : j + 1]
    return cols


def learn_dynamics_graph(
    data: FactoredTransitions,
    *,
    test: Literal["linear", "quadratic", "gcm"] = "quadratic",
    alpha: float = 0.05,
    correction: Literal["none", "bonferroni"] = "bonferroni",
    known: Mapping[str, Sequence[str]] | None = None,
    forbidden: Sequence[tuple[str, str]] = (),
    seed: int = 0,
) -> DynamicsGraph:
    """Learn the one-step dynamics graph from logged transitions.

    ``test`` picks how much nonlinearity the conditioning absorbs (see :mod:`.independence`):
    ``"linear"`` is exact for linear mechanisms; ``"quadratic"`` (the default) expands both models
    to second order, so a curved or clipped mechanism does not leak into a false edge; ``"gcm"``
    uses random Fourier features for mechanisms no low-order polynomial captures. ``known``
    pins edges that are known to exist (keyed like :meth:`DynamicsGraph.from_parents`) and
    ``forbidden`` rules out ``(input, output)`` pairs -- background knowledge is applied before the
    multiplicity correction, so it also buys power for the edges still in question.

    Rows marked ``done`` are kept: a terminal transition's ``s'`` is still a draw from the dynamics.
    Drop them beforehand if your environment resets ``s'`` on termination.
    """
    if test not in ("linear", "quadratic", "gcm"):
        raise ValueError(f"unknown test {test!r}; use 'linear', 'quadratic' or 'gcm'")
    if len(data) < 10:
        raise ValueError(f"{len(data)} transitions are too few to test any edge")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    cols = _columns(data)
    inputs = [*data.state_names, *data.action_names]
    targets: dict[str, FloatArray] = {
        next_name(s): data.next_states[:, i] for i, s in enumerate(data.state_names)
    }
    targets[REWARD] = data.rewards

    pinned: set[tuple[str, str]] = set()
    for key, pa in (known or {}).items():
        out = _as_output(key)
        if out not in targets:
            raise ValueError(f"unknown output {key!r} in known")
        pinned.update((p, out) for p in pa)
    banned = {
        (src, dst if dst == REWARD or dst.endswith("'") else next_name(dst))
        for src, dst in forbidden
    }

    candidates = [
        (src, out) for out in targets for src in inputs if (src, out) not in pinned | banned
    ]
    threshold = alpha / max(len(candidates), 1) if correction == "bonferroni" else alpha

    results: list[EdgeTest] = []
    parents: dict[str, set[str]] = {out: set() for out in targets}
    for src, out in pinned:
        if src not in cols:
            raise ValueError(f"unknown input {src!r} in known")
        parents[out].add(src)
    for src, out in candidates:
        rest_names = [name for name in inputs if name != src]
        rest = (
            np.column_stack([cols[name] for name in rest_names])
            if rest_names
            else np.zeros((len(data), 0))
        )
        y = targets[out]
        res: EdgeTestResult
        if test == "linear":
            res = partial_f_test(cols[src], rest, y, degree=1)
        elif test == "quadratic":
            res = partial_f_test(cols[src], rest, y, degree=2)
        else:
            res = gcm_test(cols[src], rest, y, seed=seed)
        present = res.p_value < threshold
        results.append(EdgeTest(src, out, res.statistic, res.p_value, present))
        if present:
            parents[out].add(src)

    return DynamicsGraph(
        state_names=data.state_names,
        action_names=data.action_names,
        parents={k: frozenset(v) for k, v in parents.items()},
        tests=tuple(results),
        method=test,
        alpha=threshold,
        n=len(data),
    )

"""Do-free estimands: the symbolic answers identification returns, and the factors they evaluate to.

An :class:`Estimand` is an expression over observational (and, for gID and transport, experimental
or per-domain) distributions -- joints, marginals, products and quotients of them. ``render()``
prints it as a formula; :func:`evaluate` computes it on discrete data as a :class:`Factor`.

:class:`Estimand` is the public type. The node classes and the evaluation helpers are the shared
building blocks of :mod:`causalrl.identification.id_algorithm`, :mod:`causalrl.transport.identify`
and the discrete estimators, not a user-facing API.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from causalrl._codes import integer_codes
from causalrl.exceptions import CausalGraphError

__all__ = ["Estimand"]


# --------------------------------------------------------------------------------------------------
# Numeric factors: discrete distributions that support the operations an estimand evaluates to.
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Factor:
    """A discrete function over ``variables``: assignment (in ``variables`` order) -> value."""

    variables: tuple[str, ...]
    table: Mapping[tuple[int, ...], float]

    def marginalize(self, over: Iterable[str]) -> Factor:
        drop = set(over) & set(self.variables)
        if not drop:
            return self
        keep = tuple(v for v in self.variables if v not in drop)
        keep_idx = [self.variables.index(v) for v in keep]
        acc: dict[tuple[int, ...], float] = defaultdict(float)
        for assignment, value in self.table.items():
            acc[tuple(assignment[i] for i in keep_idx)] += value
        return Factor(keep, dict(acc))

    def product(self, other: Factor) -> Factor:
        shared = [v for v in self.variables if v in other.variables]
        s_idx = [self.variables.index(v) for v in shared]
        o_idx = [other.variables.index(v) for v in shared]
        extra = [j for j, v in enumerate(other.variables) if v not in self.variables]
        out_vars = self.variables + tuple(other.variables[j] for j in extra)
        buckets: dict[tuple[int, ...], list[tuple[tuple[int, ...], float]]] = defaultdict(list)
        for oa, ov in other.table.items():
            buckets[tuple(oa[i] for i in o_idx)].append((oa, ov))
        acc: dict[tuple[int, ...], float] = {}
        for sa, sv in self.table.items():
            for oa, ov in buckets.get(tuple(sa[i] for i in s_idx), ()):
                acc[sa + tuple(oa[j] for j in extra)] = sv * ov
        return Factor(out_vars, acc)

    def divide(self, denominator: Factor) -> Factor:
        d_idx = [self.variables.index(v) for v in denominator.variables]
        acc: dict[tuple[int, ...], float] = {}
        for assignment, value in self.table.items():
            denom = denominator.table.get(tuple(assignment[i] for i in d_idx), 0.0)
            acc[assignment] = value / denom if denom > 0 else 0.0
        return Factor(self.variables, acc)

    def condition(self, assignment: Mapping[str, int]) -> Factor:
        fixed = {v: assignment[v] for v in self.variables if v in assignment}
        if not fixed:
            return self
        fixed_idx = {self.variables.index(v): val for v, val in fixed.items()}
        keep = tuple(v for v in self.variables if v not in fixed)
        keep_idx = [self.variables.index(v) for v in keep]
        acc: dict[tuple[int, ...], float] = {}
        for a, value in self.table.items():
            if all(a[i] == val for i, val in fixed_idx.items()):
                acc[tuple(a[i] for i in keep_idx)] = value
        return Factor(keep, acc)

    def reorder(self, variables: Sequence[str]) -> Factor:
        idx = [self.variables.index(v) for v in variables]
        return Factor(
            tuple(variables), {tuple(a[i] for i in idx): val for a, val in self.table.items()}
        )


# --------------------------------------------------------------------------------------------------
# Estimands: a symbolic expression over the observational distribution P(V).
# --------------------------------------------------------------------------------------------------
class Estimand:
    """A do-free expression for an interventional distribution over the observational law ``P(V)``.

    Render it with :meth:`render`; evaluate it on data with :func:`estimate_effect`.
    """

    def render(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class Joint(Estimand):
    """The observational marginal ``P(variables)``."""

    variables: frozenset[str]

    def render(self) -> str:
        return f"P({','.join(sorted(self.variables))})"


@dataclass(frozen=True)
class Marginal(Estimand):
    """``sum_{over} child``."""

    over: frozenset[str]
    child: Estimand

    def render(self) -> str:
        return f"sum_{{{','.join(sorted(self.over))}}} {self.child.render()}"


@dataclass(frozen=True)
class Product(Estimand):
    """A product of sub-expressions."""

    terms: tuple[Estimand, ...]

    def render(self) -> str:
        return " ".join(f"[{t.render()}]" for t in self.terms)


@dataclass(frozen=True)
class Quotient(Estimand):
    """``numerator / denominator`` (a conditional formed from a joint and its marginal)."""

    numerator: Estimand
    denominator: Estimand

    def render(self) -> str:
        return f"[{self.numerator.render()} / {self.denominator.render()}]"


@dataclass(frozen=True)
class Experiment(Estimand):
    """An available experimental c-factor ``P(variables | do(intervened))`` (a surrogate)."""

    intervened: frozenset[str]
    variables: frozenset[str]

    def render(self) -> str:
        do = ",".join(sorted(self.intervened)) or "."
        return f"P({','.join(sorted(self.variables))} | do({do}))"


@dataclass(frozen=True)
class DomainJoint(Estimand):
    """The observational marginal ``P_domain(variables)`` in a named domain (source or target)."""

    domain: str
    variables: frozenset[str]

    def render(self) -> str:
        return f"P_{self.domain}({','.join(sorted(self.variables))})"


@dataclass(frozen=True)
class DomainExperiment(Estimand):
    """An experimental c-factor ``P_domain(variables | do(intervened))`` from a named domain."""

    domain: str
    intervened: frozenset[str]
    variables: frozenset[str]

    def render(self) -> str:
        do = ",".join(sorted(self.intervened)) or "."
        return f"P_{self.domain}({','.join(sorted(self.variables))} | do({do}))"


@dataclass(frozen=True)
class EvalContext:
    """The data an estimand evaluates against: observational, experimental, and per-domain joints
    and experiments."""

    joint: Factor
    experiments: Mapping[frozenset[str], Factor]
    domains: Mapping[str, Factor]
    domain_experiments: Mapping[tuple[str, frozenset[str]], Factor]


def evaluate(estimand: Estimand, ctx: EvalContext) -> Factor:
    """Evaluate an estimand against the observational, experimental, and domain data in ``ctx``."""
    if isinstance(estimand, Joint):
        return ctx.joint.marginalize(set(ctx.joint.variables) - estimand.variables)
    if isinstance(estimand, DomainJoint):
        if estimand.domain not in ctx.domains:
            raise CausalGraphError(f"missing {estimand.domain!r} domain data")
        domain = ctx.domains[estimand.domain]
        return domain.marginalize(set(domain.variables) - estimand.variables)
    if isinstance(estimand, Experiment):
        if estimand.intervened not in ctx.experiments:
            raise CausalGraphError(f"missing experiment do({sorted(estimand.intervened)})")
        full = ctx.experiments[estimand.intervened]  # the joint over V with `intervened` randomized
        intervened = set(estimand.intervened)
        # Q[V\z] = P(V\z | do(z)) = P(V\z | z) under randomization: condition on the intervened set.
        conditional = full.divide(full.marginalize(set(full.variables) - intervened))
        return conditional.marginalize(set(full.variables) - (set(estimand.variables) | intervened))
    if isinstance(estimand, DomainExperiment):
        key = (estimand.domain, estimand.intervened)
        if key not in ctx.domain_experiments:
            raise CausalGraphError(
                f"missing {estimand.domain!r} experiment do({sorted(estimand.intervened)})"
            )
        full = ctx.domain_experiments[key]
        intervened = set(estimand.intervened)
        conditional = full.divide(full.marginalize(set(full.variables) - intervened))
        return conditional.marginalize(set(full.variables) - (set(estimand.variables) | intervened))
    if isinstance(estimand, Marginal):
        return evaluate(estimand.child, ctx).marginalize(estimand.over)
    if isinstance(estimand, Product):
        result = evaluate(estimand.terms[0], ctx)
        for term in estimand.terms[1:]:
            result = result.product(evaluate(term, ctx))
        return result
    if isinstance(estimand, Quotient):
        return evaluate(estimand.numerator, ctx).divide(evaluate(estimand.denominator, ctx))
    raise TypeError(f"unknown estimand node: {type(estimand).__name__}")


def eval_observational(estimand: Estimand, joint: Factor) -> Factor:
    return evaluate(estimand, EvalContext(joint, {}, {}, {}))


def marginal(over: Iterable[str], child: Estimand) -> Estimand:
    over = frozenset(over)
    return child if not over else Marginal(over, child)


def product(terms: Sequence[Estimand]) -> Estimand:
    return terms[0] if len(terms) == 1 else Product(tuple(terms))


def empirical_joint(data: Mapping[str, np.ndarray], variables: Iterable[str]) -> Factor:
    """The empirical joint pmf of integer-coded columns (``ValueError`` on a continuous one)."""
    names = tuple(sorted(variables))
    n = len(data[names[0]])
    counts: dict[tuple[int, ...], int] = defaultdict(int)
    for row in zip(*(integer_codes(data[name], name).tolist() for name in names), strict=True):
        counts[row] += 1
    return Factor(names, {key: count / n for key, count in counts.items()})

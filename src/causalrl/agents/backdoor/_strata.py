"""Stratum arithmetic the tabular back-door agents share: the back-door and transport formulas over
discrete strata, and the per-stratum action lookup ``act`` reads at an observation."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from typing import Any

import numpy as np

from causalrl.agents._common import greedy_action

__all__ = [
    "backdoor_value",
    "context_key",
    "match",
    "scalar",
    "stratum_action",
    "stratum_action_values",
    "transport_value",
]


def backdoor_value(
    action: int,
    data: Mapping[str, np.ndarray],
    treatment: str,
    outcome: str,
    adjustment: tuple[str, ...],
) -> float:
    """Back-door formula: sum over adjustment strata of P(z) * E[Y | treatment=action, z]."""
    a = np.asarray(data[treatment])
    y = np.asarray(data[outcome], dtype=float)
    if not adjustment:
        sel = y[a == action]
        return float(sel.mean()) if sel.size else 0.0
    strata = np.stack([np.asarray(data[z]) for z in adjustment], axis=1)
    total = 0.0
    for stratum in np.unique(strata, axis=0):
        in_z = np.all(strata == stratum, axis=1)
        p_z = float(in_z.mean())
        in_az = in_z & (a == action)
        # On a positivity gap (action unseen in a stratum) fall back to the stratum-marginal mean.
        outcome_mean = float(y[in_az].mean()) if in_az.any() else float(y[in_z].mean())
        total += p_z * outcome_mean
    return total


def match(
    data: Mapping[str, np.ndarray], variables: tuple[str, ...], combo: tuple[object, ...]
) -> np.ndarray:
    """Boolean mask over ``data`` where every ``variables[i] == combo[i]`` (all-true if empty)."""
    length = len(next(iter(data.values())))
    mask = np.ones(length, dtype=bool)
    for variable, value in zip(variables, combo, strict=True):
        mask &= np.asarray(data[variable]) == value
    return mask


def transport_value(
    action: int,
    source: Mapping[str, np.ndarray],
    treatment: str,
    outcome: str,
    adjust: tuple[str, ...],
    transport: tuple[str, ...],
    target_covariates: Mapping[str, np.ndarray],
) -> float:
    """Transport formula ``Σ_s Σ_t P_src(s) · P_tgt(t) · E_src[Y | action, s, t]``.

    ``adjust`` are back-door confounders weighted by the SOURCE marginal; ``transport`` are the
    selection variables weighted by the TARGET marginal (from ``target_covariates``). Assumes the
    adjust and transport blocks are independent (the transportable-by-S-admissible-adjustment case).
    """
    a = np.asarray(source[treatment])
    y = np.asarray(source[outcome], dtype=float)
    adj_levels = [np.unique(np.asarray(source[v])) for v in adjust]
    tr_levels = [np.unique(np.asarray(target_covariates[v])) for v in transport]
    total = 0.0
    for adj_combo in itertools.product(*adj_levels):
        src_adj = match(source, adjust, adj_combo)
        p_adj = float(src_adj.mean())
        if p_adj == 0.0:
            continue
        for tr_combo in itertools.product(*tr_levels):
            p_tr = float(match(target_covariates, transport, tr_combo).mean())
            if p_tr == 0.0:
                continue
            cell = src_adj & match(source, transport, tr_combo) & (a == action)
            if cell.any():
                mean_y = float(y[cell].mean())
            else:
                # Positivity gap: fall back to the stratum mean ignoring the action.
                stratum = src_adj & match(source, transport, tr_combo)
                mean_y = float(y[stratum].mean()) if stratum.any() else 0.0
            total += p_adj * p_tr * mean_y
    return total


def scalar(value: Any) -> Any:
    """Unwrap a 0-d numpy value to a plain Python scalar, so it hashes with a stratum key."""
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def context_key(
    observation: Mapping[str, Any], variables: tuple[str, ...]
) -> tuple[Any, ...] | None:
    """``observation``'s values for ``variables``, or ``None`` when it carries none of them.

    ``None`` means "no context observed", for which the marginal ``argmax_a E[Y | do(a)]`` is the
    right decision. A PARTIAL context raises instead: quietly marginalizing away a covariate the
    outcome model conditions on would answer a different query than the caller asked.
    """
    if not variables:
        return None
    present = tuple(v for v in variables if v in observation)
    if not present:
        return None
    if len(present) != len(variables):
        missing = sorted(set(variables) - set(present))
        raise KeyError(
            f"observation is missing {missing}: supply every conditioning variable "
            f"{list(variables)} for the contextual decision, or none of them for the marginal one"
        )
    return tuple(scalar(observation[v]) for v in variables)


def stratum_action_values(
    data: Mapping[str, np.ndarray],
    treatment: str,
    outcome: str,
    variables: tuple[str, ...],
    n_actions: int,
) -> dict[tuple[Any, ...], tuple[float, ...]]:
    """Cache ``Ehat[Y | A=a, Z=z]`` per action, for every stratum ``z`` of ``variables`` in
    ``data``.

    These are the same conditional means the back-door formula averages over — kept per stratum
    instead of summed away, which is what lets ``act`` condition on an observation. On a positivity
    gap (an action never played in a stratum) the stratum's marginal mean stands in, matching
    :func:`backdoor_value`.

    A continuous column puts every row in a stratum of its own. The marginal mean then stands in
    everywhere and all actions tie, whatever their effects, so that raises ``ValueError``.
    """
    if not variables:
        return {}
    actions = np.asarray(data[treatment])
    y = np.asarray(data[outcome], dtype=float)
    strata = np.stack([np.asarray(data[v]) for v in variables], axis=1)
    table: dict[tuple[Any, ...], tuple[float, ...]] = {}
    compared = False
    for stratum in np.unique(strata, axis=0):
        in_z = np.all(strata == stratum, axis=1)
        marginal = float(y[in_z].mean())
        cells = [in_z & (actions == a) for a in range(n_actions)]
        compared = compared or sum(bool(cell.any()) for cell in cells) > 1
        table[tuple(scalar(v) for v in stratum)] = tuple(
            float(y[cell].mean()) if cell.any() else marginal for cell in cells
        )
    fractional = [v for v in variables if _is_fractional(data[v])]
    if fractional and not compared and np.unique(actions).size > 1:
        raise ValueError(
            f"no two actions share a stratum of {fractional}: the values look continuous, so every "
            "action would get the same estimate. Bin them, or use FunctionApproxBackdoorAgent "
            "(CausalMBRLAgent(..., continuous_confounder=True))"
        )
    return table


def _is_fractional(column: Any) -> bool:
    values = np.asarray(column)
    return values.dtype.kind == "f" and bool(np.any(values != np.rint(values)))


def stratum_action(
    table: Mapping[tuple[Any, ...], tuple[float, ...]],
    observation: Mapping[str, Any],
    variables: tuple[str, ...],
    marginal_action: int,
) -> int:
    """``argmax_a Ehat[Y | A=a, Z=z]`` at the observed stratum.

    Falls back to ``marginal_action`` when there is no context to condition on: no ``variables``
    at all, none of them supplied, or a stratum that never appears in the logs.
    """
    key = context_key(observation, variables)
    row = table.get(key) if key is not None else None
    if row is None:
        return int(marginal_action)
    return greedy_action(row)

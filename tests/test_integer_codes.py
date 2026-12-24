"""A continuous column must never be truncated into a discrete routine."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from causalrl import (
    CausalGraph,
    CausalMBRLAgent,
    conditional_mutual_information,
    discover,
    discover_interventional,
    discover_latent,
    estimate_effect,
    localize_mechanism_shift,
)
from causalrl._codes import integer_codes
from causalrl.agents.imitation import BehavioralCloning, CausalImitator
from causalrl.transport.estimate import transport_gcomp


def _confounded(n: int = 2000) -> dict[str, np.ndarray]:
    """``Z`` in ``[0, 0.45]`` drives both ``A`` and ``Y``; truncating it leaves a constant."""
    rng = np.random.default_rng(0)
    z = 0.45 * rng.random(n)
    a = (rng.random(n) < z / 0.45).astype(int)
    y = (rng.random(n) < 0.2 + z).astype(int)
    return {"A": a, "Y": y, "Z": z}


_GRAPH = CausalGraph(directed_edges=[("Z", "A"), ("Z", "Y"), ("A", "Y")])
_NAMES = ["A", "Y", "Z"]


@pytest.mark.parametrize(
    "call",
    [
        lambda d: conditional_mutual_information(d, "Z", "Y", []),
        lambda d: conditional_mutual_information(d, "A", "Y", ["Z"]),
        lambda d: discover(d, _NAMES),
        lambda d: discover_latent(d, _NAMES),
        lambda d: discover_interventional({**d, "Z": d["A"]}, {"A": d}, _NAMES),
        lambda d: estimate_effect(_GRAPH, ["A"], ["Y"], d, do={"A": 1}),
        lambda d: transport_gcomp(d, d, treatment="A", outcome="Y", adjustment=["Z"]),
        lambda d: localize_mechanism_shift({"a": d, "b": d}, graph=_GRAPH),
        lambda d: CausalImitator(2, ["Z"]).fit(d, action="A"),
        lambda d: BehavioralCloning(2).fit(d, action="Z"),
    ],
)
def test_discrete_routines_refuse_a_continuous_column(
    call: Callable[[dict[str, np.ndarray]], object],
) -> None:
    with pytest.raises(ValueError, match="'Z' is not integer-coded"):
        call(_confounded())


def test_the_refusal_names_the_alternative_where_there_is_one() -> None:
    data = _confounded()
    with pytest.raises(ValueError, match='method="regression"'):
        localize_mechanism_shift({"a": data, "b": data}, graph=_GRAPH)


def test_an_imitator_refuses_a_continuous_observation_after_a_discrete_fit() -> None:
    data = _confounded()
    agent = CausalImitator(2, ["Z"], seed=0).fit({**data, "Z": data["Y"]}, action="A")
    assert agent.act({"Z": 1.0}) in (0, 1)
    with pytest.raises(ValueError, match="'Z' is not integer-coded"):
        agent.act({"Z": 0.7})


def test_integral_columns_of_any_dtype_pass_unchanged() -> None:
    for column in (
        np.array([0, 2, 1]),
        np.array([0.0, 2.0, 1.0]),
        np.array([0, 2, 1], dtype=np.uint8),
        np.array([[0], [2], [1]]),
        [0, 2, 1],
    ):
        codes = integer_codes(column, "Z")
        assert codes.dtype == np.int64
        assert codes.tolist() == [0, 2, 1]
    assert integer_codes(np.array([True, False]), "Z").tolist() == [1, 0]
    assert integer_codes(np.zeros(0), "Z").size == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.5, 2.9999999])
def test_near_integers_and_non_finite_values_are_refused_not_rounded(bad: float) -> None:
    with pytest.raises(ValueError, match="1 of 3 values"):
        integer_codes(np.array([1.0, bad, 2.0]), "Z")


def test_a_continuous_confounder_does_not_silently_tie_the_tabular_backdoor_agent() -> None:
    # Strata compare by value, so nothing is truncated; but each row is then a stratum of its own,
    # and an effect of 0.3 used to come back as two equal values and arm 0.
    rng = np.random.default_rng(0)
    z = rng.random(4000)
    a = (rng.random(4000) < z).astype(int)
    data = {"A": a, "Y": (rng.random(4000) < 0.2 + 0.3 * z + 0.3 * a).astype(float), "Z": z}
    with pytest.raises(ValueError, match="no two actions share a stratum of \\['Z'\\]"):
        CausalMBRLAgent(2, graph=_GRAPH).fit(data)
    binned = CausalMBRLAgent(2, graph=_GRAPH).fit({**data, "Z": np.floor(10 * z) / 10})
    assert binned.act({}) == 1  # fractional levels that repeat are still fine

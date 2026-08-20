"""Structure kill gate at CI size (plan: sub-project 4, plan-in-model)."""

from __future__ import annotations

from examples.plan_in_model_gate import run_structure_gate


def test_structure_gate_passes_at_reduced_size() -> None:
    result = run_structure_gate(n_seeds=3, n=8_000)
    assert result["causal_regret"] < result["wrong_structure_regret"]
    assert result["gap_ci_low"] > 0.0
    assert result["passed"] is True

"""Structure and lookahead kill gates at CI size (plan: sub-project 4, plan-in-model)."""

from __future__ import annotations

from examples.plan_in_model_gate import (
    run_lookahead_gate,
    run_myopia_neutral_gate,
    run_structure_gate,
)


def test_structure_gate_passes_at_reduced_size() -> None:
    result = run_structure_gate(n_seeds=3, n=8_000)
    assert result["causal_regret"] < result["wrong_structure_regret"]
    assert result["gap_ci_low"] > 0.0
    assert result["n_seeds_causal_won"] == 3
    assert result["passed"] is True


def test_randomized_log_shows_no_structure_advantage() -> None:
    """Negative control: with no confounding, the wrong-structure model costs nothing."""
    result = run_structure_gate(n_seeds=3, n=8_000, randomized=True)
    assert result["gap_ci_low"] <= 0.0 <= result["gap_ci_high"]


def test_lookahead_gate_passes_at_reduced_size() -> None:
    result = run_lookahead_gate(n=8_000, horizon=3)
    assert result["lookahead_return"] > result["myopic_return"]
    assert result["passed"] is True


def test_myopia_neutral_gate_shows_no_lookahead_advantage() -> None:
    """Negative control: with no delayed consequence, lookahead should not beat myopia."""
    result = run_myopia_neutral_gate(n=8_000, horizon=3)
    assert result["lookahead_return"] <= result["myopic_return"]

"""Evaluation: the episode harness, regret metrics, the confounded benchmarks and the MBRL probe.

Every public name whose home module lives here is re-exported, lazily: a name's module is imported
on first access, so importing this package costs nothing (and, for the torch-backed modules, does
not import PyTorch). ``causalrl`` itself is the canonical import; this is the second spelling a
caller reasonably reaches for. The list is generated from the top-level table by
``tools/sync_exports.py``.
"""

from typing import TYPE_CHECKING as _TYPE_CHECKING

from causalrl._lazy import lazy_namespace

# BEGIN GENERATED NAMESPACE (tools/sync_exports.py)
_EXPORTS: dict[str, tuple[str, str]] = {
    "BenchmarkEstimate": ("causalrl.eval.benchmark", "BenchmarkEstimate"),
    "report_to_dict": ("causalrl.eval.benchmark", "report_to_dict"),
    "run_confounded_chain_benchmark": ("causalrl.eval.benchmark", "run_confounded_chain_benchmark"),
    "run_frontdoor_benchmark": ("causalrl.eval.benchmark", "run_frontdoor_benchmark"),
    "run_episodes": ("causalrl.eval.harness", "run_episodes"),
    "cumulative_regret": ("causalrl.eval.metrics", "cumulative_regret"),
    "finite_horizon_regret": ("causalrl.eval.metrics", "finite_horizon_regret"),
}

__all__ = [
    "BenchmarkEstimate",
    "cumulative_regret",
    "finite_horizon_regret",
    "report_to_dict",
    "run_confounded_chain_benchmark",
    "run_episodes",
    "run_frontdoor_benchmark",
]

if _TYPE_CHECKING:
    from causalrl.eval.benchmark import BenchmarkEstimate as BenchmarkEstimate
    from causalrl.eval.benchmark import report_to_dict as report_to_dict
    from causalrl.eval.benchmark import (
        run_confounded_chain_benchmark as run_confounded_chain_benchmark,
    )
    from causalrl.eval.benchmark import run_frontdoor_benchmark as run_frontdoor_benchmark
    from causalrl.eval.harness import run_episodes as run_episodes
    from causalrl.eval.metrics import cumulative_regret as cumulative_regret
    from causalrl.eval.metrics import finite_horizon_regret as finite_horizon_regret
# END GENERATED NAMESPACE

__getattr__, __dir__ = lazy_namespace(__name__, _EXPORTS)

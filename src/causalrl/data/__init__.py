"""Logged data: transitions, trajectory logs and their builders, decision logs, streaming joins.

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
    "TrajectoryLogBuilder": ("causalrl.data.builder", "TrajectoryLogBuilder"),
    "ConfoundedTrajectoryDataset": ("causalrl.data.dataset", "ConfoundedTrajectoryDataset"),
    "Transition": ("causalrl.data.dataset", "Transition"),
    "generate_logs": ("causalrl.data.dataset", "generate_logs"),
    "FeatureDecisionLog": ("causalrl.data.logged", "FeatureDecisionLog"),
    "LoggedDecision": ("causalrl.data.logged", "LoggedDecision"),
    "LoggedDecisions": ("causalrl.data.logged", "LoggedDecisions"),
    "PositivityReport": ("causalrl.data.logged", "PositivityReport"),
    "TrajectoryLog": ("causalrl.data.trajectory", "TrajectoryLog"),
    "FactoredTransitions": ("causalrl.data.transitions", "FactoredTransitions"),
    "collect_transitions": ("causalrl.data.transitions", "collect_transitions"),
}

__all__ = [
    "ConfoundedTrajectoryDataset",
    "FactoredTransitions",
    "FeatureDecisionLog",
    "LoggedDecision",
    "LoggedDecisions",
    "PositivityReport",
    "TrajectoryLog",
    "TrajectoryLogBuilder",
    "Transition",
    "collect_transitions",
    "generate_logs",
]

if _TYPE_CHECKING:
    from causalrl.data.builder import TrajectoryLogBuilder as TrajectoryLogBuilder
    from causalrl.data.dataset import ConfoundedTrajectoryDataset as ConfoundedTrajectoryDataset
    from causalrl.data.dataset import Transition as Transition
    from causalrl.data.dataset import generate_logs as generate_logs
    from causalrl.data.logged import FeatureDecisionLog as FeatureDecisionLog
    from causalrl.data.logged import LoggedDecision as LoggedDecision
    from causalrl.data.logged import LoggedDecisions as LoggedDecisions
    from causalrl.data.logged import PositivityReport as PositivityReport
    from causalrl.data.trajectory import TrajectoryLog as TrajectoryLog
    from causalrl.data.transitions import FactoredTransitions as FactoredTransitions
    from causalrl.data.transitions import collect_transitions as collect_transitions
# END GENERATED NAMESPACE

__getattr__, __dir__ = lazy_namespace(__name__, _EXPORTS)

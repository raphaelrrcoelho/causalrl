"""Counterfactual data augmentation: more valid transitions from the ones you logged.

Two ways to manufacture experience an off-policy learner can train on, both driven by
:mod:`causalrl.dynamics`:

* :func:`coda_augment` -- recombine causally independent sub-processes of two logged transitions
  (CoDA, Pitis et al. 2020). Fits nothing; trusts only the graph.
* :func:`counterfactual_actions` -- replay each logged transition under the actions that were not
  taken, with its own abducted noise (Lu et al. 2020). Trusts a fitted
  :class:`~causalrl.dynamics.AdditiveNoiseDynamics`, and refuses when the mechanisms it would
  imagine through fit poorly.

The output is a :class:`~causalrl.dynamics.FactoredTransitions`; :func:`to_arrays` and
:func:`add_to_replay_buffer` hand it to an existing training loop.
"""

from causalrl.augment.buffers import add_to_replay_buffer, to_arrays
from causalrl.augment.coda import Component, coda_augment, independent_components
from causalrl.augment.counterfactual import (
    LowFidelityError,
    action_dependent_outputs,
    counterfactual_actions,
)

__all__ = [
    "Component",
    "LowFidelityError",
    "action_dependent_outputs",
    "add_to_replay_buffer",
    "coda_augment",
    "counterfactual_actions",
    "independent_components",
    "to_arrays",
]

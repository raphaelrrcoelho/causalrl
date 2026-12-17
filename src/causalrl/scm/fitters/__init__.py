"""Mechanism fitters: (parent columns, child column) -> a fitted structural equation.

Each fitter returns the mechanism, the exogenous distribution its noise is drawn from, whether
that noise is recoverable from (parents, value) — which decides whether counterfactuals at this
node are identified — and a held-out-comparable fit score.

One module per family: :mod:`.discrete` (:class:`TabularCPT`, :class:`PoissonGLMFit`),
:mod:`.continuous` (:class:`LinearGaussianFit`, :class:`ANMFit`, :class:`NeuralFit`) and
:mod:`.pinned` (:class:`PinnedMechanism`); :mod:`._base` holds the shared result type and
:class:`MechanismFitter` protocol. :class:`~causalrl.scm.continuous.bayesian_fit.BayesianLinearFit`
lives with the continuous-abduction code it feeds.
"""

from causalrl.scm.fitters._base import FittedMechanism, MechanismFitter, evaluate_holdout
from causalrl.scm.fitters.continuous import ANMFit, LinearGaussianFit, NeuralFit
from causalrl.scm.fitters.discrete import PoissonGLMFit, TabularCPT
from causalrl.scm.fitters.pinned import PinnedMechanism

__all__ = [
    "ANMFit",
    "FittedMechanism",
    "LinearGaussianFit",
    "MechanismFitter",
    "NeuralFit",
    "PinnedMechanism",
    "PoissonGLMFit",
    "TabularCPT",
    "evaluate_holdout",
]

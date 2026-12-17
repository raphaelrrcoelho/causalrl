"""Typed exceptions. Causal misuse fails loudly, never silently."""


class CausalRLError(Exception):
    """Base class for all causalrl errors."""


class CausalGraphError(CausalRLError):
    """Invalid graph operation (unknown node, cycle, malformed edge)."""


class NotIdentifiableError(CausalRLError):
    """A causal query is not identifiable from the available data."""

    def __init__(self, message: str, witness: object | None = None) -> None:
        super().__init__(message)
        self.witness = witness


class RealizabilityError(CausalRLError):
    """A counterfactual query cannot be realized from the given evidence."""


class UnverifiedAssumptionError(CausalRLError):
    """A method's claimed guarantee requires an assumption the caller has not declared."""


class CausalInterfaceUnavailableError(CausalRLError):
    """The causal interface is not available on this wrapper.

    Raised when a method that requires a live SCM and a named reward node is called
    on a :class:`~causalrl.envs.wrapper.CausalEnvWrapper` that was constructed without
    them (e.g. wrapping a :class:`~causalrl.envs.base.ConfoundedMDP` that carries
    ``scm=None``, or without passing a ``reward_node``).
    """


class EstimandNotSupportedError(CausalRLError):
    """The effect is identifiable, but not by the back-door adjustment the estimators implement.

    For example, it needs front-door or general ID. Raised by
    :func:`~causalrl.estimate.compile_estimand`; certifiers turn it into an honest hedge rather
    than an incorrect estimate.
    """


class KindNotLicensedError(CausalRLError, TypeError):
    """A stronger equilibrium ``Kind`` is requested than the learner topology licenses.

    Also a :class:`TypeError`, which it was before it joined the :class:`CausalRLError` hierarchy.
    """


class LowFidelityError(CausalRLError, ValueError):
    """A mechanism a counterfactual must imagine fits the held-out data too poorly to trust.

    Also a :class:`ValueError`, which it was before it joined the :class:`CausalRLError` hierarchy.
    """

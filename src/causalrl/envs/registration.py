"""Gymnasium env registration for causalrl demo environments.

Call :func:`register_envs` (or simply ``import causalrl``, which calls it automatically)
to add every step environment of the suite to the Gymnasium registry, so each can be built with
:func:`gymnasium.make` -- keyword arguments are forwarded to its constructor, e.g.
``gymnasium.make("causalrl/ConfoundedGridworld-v0", size=4, seed=0)``.

Registered IDs
--------------
``causalrl/StructuralCausalBandit-v0``
    The confounded chain bandit (``U->X1->X2->X3->Y``, ``X1<->Y``), via
    :func:`~causalrl.envs.suite.scbandit.make_confounded_chain_env` (default ``n_mc=2000``).
``causalrl/FrontdoorBandit-v0``
    The front-door / cholesterol bandit (``X->Z->Y``, ``X<->Y``, ``Z`` non-manipulable), via
    :func:`~causalrl.envs.suite.scbandit.make_frontdoor_env`.
``causalrl/ConfoundedContextualBandit-v0``, ``causalrl/CounterfactualBandit-v0``,
``causalrl/MABUC-v0``
    One-step confounded bandits.
``causalrl/ConfoundedGridworld-v0``, ``causalrl/DTR-v0``, ``causalrl/SequentialDTR-v0``,
``causalrl/SequentialMABUC-v0``
    Finite-horizon confounded MDPs (:class:`~causalrl.envs.base.ConfoundedMDP`).
``causalrl/DistractorReach-v0``
    The factored reach task with distractor state dimensions.

Every confounded environment reports its hidden confounders under ``info["confounders"]``.

Not registered: :class:`~causalrl.envs.suite.simpson_bandit.SimpsonBandit`,
:class:`~causalrl.envs.suite.continuous_confounded.ContinuousConfoundedBandit` and
:class:`~causalrl.envs.suite.transport_bandit.TransportableConfoundedBandit` are batch samplers
(``sample(n)``), not step environments, and :class:`~causalrl.envs.suite.scbandit.
StructuralCausalBanditEnv` needs an SCM and graph, which the two factory IDs above supply.

Registration is idempotent: a module-level flag prevents double-registration warnings from
Gymnasium when the module is imported more than once in the same process.
"""

from __future__ import annotations

import gymnasium

# Step environments whose constructor needs no arguments: id -> "module:Class".
_CLASS_ENTRY_POINTS: dict[str, str] = {
    "causalrl/ConfoundedContextualBandit-v0": (
        "causalrl.envs.suite.confounded_context:ConfoundedContextualBandit"
    ),
    "causalrl/CounterfactualBandit-v0": (
        "causalrl.envs.suite.counterfactual_bandit:CounterfactualBanditEnv"
    ),
    "causalrl/MABUC-v0": "causalrl.envs.suite.mabuc:MABUCEnv",
    "causalrl/ConfoundedGridworld-v0": "causalrl.envs.suite.gridworld:ConfoundedGridworld",
    "causalrl/DTR-v0": "causalrl.envs.suite.dtr:DTREnv",
    "causalrl/SequentialDTR-v0": "causalrl.envs.suite.seq_dtr:SequentialDTREnv",
    "causalrl/SequentialMABUC-v0": "causalrl.envs.suite.seq_mabuc:SequentialMABUCEnv",
    "causalrl/DistractorReach-v0": "causalrl.envs.suite.factored:DistractorReachEnv",
}

# Module-level flag: registration is performed at most once per process.
# Lowercase to avoid pyright's reportConstantRedefinition on bool re-assignment.
_registered: bool = False


def register_envs() -> None:
    """Register causalrl demo environments in the Gymnasium registry.

    Calling this function more than once in the same process is safe (idempotent).

    After calling this function (or importing ``causalrl``), you can use::

        import gymnasium
        import causalrl  # triggers register_envs()

        env = gymnasium.make("causalrl/StructuralCausalBandit-v0")
        vec = gymnasium.make_vec("causalrl/StructuralCausalBandit-v0", num_envs=2)
    """
    global _registered
    if _registered:
        return

    # gymnasium.register has an incompletely typed `kwargs` dict parameter in the stubs;
    # suppress the resulting pyright reportUnknownMemberType at each call site.
    gymnasium.register(  # type: ignore[reportUnknownMemberType]
        id="causalrl/StructuralCausalBandit-v0",
        entry_point="causalrl.envs.suite.scbandit:make_confounded_chain_env",
        # disable_env_checker keeps CI fast; callers can re-enable via check_env.
        disable_env_checker=True,
    )

    gymnasium.register(  # type: ignore[reportUnknownMemberType]
        id="causalrl/FrontdoorBandit-v0",
        entry_point="causalrl.envs.suite.scbandit:make_frontdoor_env",
        disable_env_checker=True,
    )

    for env_id, entry_point in _CLASS_ENTRY_POINTS.items():
        gymnasium.register(  # type: ignore[reportUnknownMemberType]
            id=env_id, entry_point=entry_point, disable_env_checker=True
        )

    _registered = True

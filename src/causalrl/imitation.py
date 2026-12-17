"""Deprecated: split in 3.1.0 into :mod:`causalrl.identification.imitation` (``is_imitable``,
``imitation_backdoor_set``) and :mod:`causalrl.agents.imitation` (the imitators); removed in 4.0.
"""

from causalrl._deprecation import moved_attributes

__getattr__ = moved_attributes(
    __name__,
    {
        "imitation_backdoor_set": "causalrl.identification.imitation",
        "is_imitable": "causalrl.identification.imitation",
        "BehavioralCloning": "causalrl.agents.imitation",
        "CausalImitator": "causalrl.agents.imitation",
    },
)

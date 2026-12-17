"""Identification: decide whether a causal query is computable from the data, and say how.

The ID algorithm and its experiment-aware variants (:mod:`.id_algorithm`) return a do-free
:class:`~causalrl.identification.estimand.Estimand`; :mod:`.criteria` holds the graphical
criteria, :mod:`.intervention_sets` the minimal intervention sets for structural bandits,
:mod:`.imitation` imitability, and :mod:`.counterfactual` the counterfactual queries. Bounds for
what is not identified live in :mod:`causalrl.bounds`; transportability in
:mod:`causalrl.transport`.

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
    "counterfactual_expectation": (
        "causalrl.identification.counterfactual",
        "counterfactual_expectation",
    ),
    "effect_of_treatment_on_treated": (
        "causalrl.identification.counterfactual",
        "effect_of_treatment_on_treated",
    ),
    "backdoor_adjustment_set": ("causalrl.identification.criteria", "backdoor_adjustment_set"),
    "is_backdoor_admissible": ("causalrl.identification.criteria", "is_backdoor_admissible"),
    "Estimand": ("causalrl.identification.estimand", "Estimand"),
    "identify_effect": ("causalrl.identification.id_algorithm", "identify_effect"),
    "identify_effect_certified": (
        "causalrl.identification.id_algorithm",
        "identify_effect_certified",
    ),
    "identify_effect_with_experiments": (
        "causalrl.identification.id_algorithm",
        "identify_effect_with_experiments",
    ),
    "is_gid_identifiable": ("causalrl.identification.id_algorithm", "is_gid_identifiable"),
    "is_identifiable": ("causalrl.identification.id_algorithm", "is_identifiable"),
    "is_identifiable_effect": ("causalrl.identification.id_algorithm", "is_identifiable_effect"),
    "imitation_backdoor_set": ("causalrl.identification.imitation", "imitation_backdoor_set"),
    "is_imitable": ("causalrl.identification.imitation", "is_imitable"),
    "AdmissibleInterventions": (
        "causalrl.identification.intervention_sets",
        "AdmissibleInterventions",
    ),
    "minimal_intervention_sets": (
        "causalrl.identification.intervention_sets",
        "minimal_intervention_sets",
    ),
    "pomis": ("causalrl.identification.intervention_sets", "pomis"),
    "requires_experiment": ("causalrl.identification.intervention_sets", "requires_experiment"),
}

__all__ = [
    "AdmissibleInterventions",
    "Estimand",
    "backdoor_adjustment_set",
    "counterfactual_expectation",
    "effect_of_treatment_on_treated",
    "identify_effect",
    "identify_effect_certified",
    "identify_effect_with_experiments",
    "imitation_backdoor_set",
    "is_backdoor_admissible",
    "is_gid_identifiable",
    "is_identifiable",
    "is_identifiable_effect",
    "is_imitable",
    "minimal_intervention_sets",
    "pomis",
    "requires_experiment",
]

if _TYPE_CHECKING:
    from causalrl.identification.counterfactual import (
        counterfactual_expectation as counterfactual_expectation,
    )
    from causalrl.identification.counterfactual import (
        effect_of_treatment_on_treated as effect_of_treatment_on_treated,
    )
    from causalrl.identification.criteria import backdoor_adjustment_set as backdoor_adjustment_set
    from causalrl.identification.criteria import is_backdoor_admissible as is_backdoor_admissible
    from causalrl.identification.estimand import Estimand as Estimand
    from causalrl.identification.id_algorithm import identify_effect as identify_effect
    from causalrl.identification.id_algorithm import (
        identify_effect_certified as identify_effect_certified,
    )
    from causalrl.identification.id_algorithm import (
        identify_effect_with_experiments as identify_effect_with_experiments,
    )
    from causalrl.identification.id_algorithm import is_gid_identifiable as is_gid_identifiable
    from causalrl.identification.id_algorithm import is_identifiable as is_identifiable
    from causalrl.identification.id_algorithm import (
        is_identifiable_effect as is_identifiable_effect,
    )
    from causalrl.identification.imitation import imitation_backdoor_set as imitation_backdoor_set
    from causalrl.identification.imitation import is_imitable as is_imitable
    from causalrl.identification.intervention_sets import (
        AdmissibleInterventions as AdmissibleInterventions,
    )
    from causalrl.identification.intervention_sets import (
        minimal_intervention_sets as minimal_intervention_sets,
    )
    from causalrl.identification.intervention_sets import pomis as pomis
    from causalrl.identification.intervention_sets import requires_experiment as requires_experiment
# END GENERATED NAMESPACE

__getattr__, __dir__ = lazy_namespace(__name__, _EXPORTS)

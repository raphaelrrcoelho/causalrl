"""certify_decision: a one-call decision-certificate front door over the decision stack.

Given confounded / off-policy logs of a binary decision — "does action 1 outperform action 0?" —
report whether that decision is robust to hidden confounding. It is an ergonomic orchestrator,
not new theory: it composes the documented decision stack — the cheap sign-robustness
certificate (:func:`~causalrl.bounds.partial.pivotality_certificate`) and, when logging
propensities are supplied, the marginal-sensitivity-model tipping point
(:func:`~causalrl.bounds.partial.tipping_gamma` over
:func:`~causalrl.ope.bounds.msm_contribution_bounds`) — into a single call with a human-readable
verdict. :class:`PolicyValueContrast` is the typed input any external estimator packs its logs into
for :func:`certify_estimate`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from causalrl.bounds.partial import (
    Interval,
    PivotalityCertificate,
    pivotality_certificate,
    tipping_gamma,
)
from causalrl.certify.certificate import (
    Assumption,
    Certificate,
    EstimandSpec,
    Hedge,
    Kind,
    Provenance,
)
from causalrl.ope.bounds import msm_contribution_bounds


@dataclass(frozen=True)
class PolicyValueContrast:
    """An off-policy value contrast ``V(pi_on) - V(pi_off)`` in the terms certify_estimate needs.

    Supply MSM evidence (``logging_propensities`` + ``target_on`` + ``target_off``) and/or
    structural evidence (``treated`` + ``confounder_bins`` or ``mi_cap``); at least one layer
    must be runnable. See :func:`causalrl.certify_estimate`.
    """

    outcomes: Sequence[float]
    logging_propensities: Sequence[float] | None = None
    target_on: Sequence[float] | None = None
    target_off: Sequence[float] | None = None
    treated: Sequence[int] | None = None
    confounder_bins: Sequence[int] | None = None
    mi_cap: float | None = None

    def __post_init__(self) -> None:
        y = np.asarray(self.outcomes, dtype=float)
        if y.size == 0:
            raise ValueError("outcomes must be non-empty")
        n = int(y.size)
        if self.logging_propensities is not None:
            if self.target_on is None or self.target_off is None:
                raise ValueError("logging_propensities requires target_on and target_off")
            e0 = np.asarray(self.logging_propensities, dtype=float)
            on = np.asarray(self.target_on, dtype=float)
            off = np.asarray(self.target_off, dtype=float)
            if not (e0.size == on.size == off.size == n):
                raise ValueError(
                    "outcomes, logging_propensities, target_on, target_off must be equal length"
                )
            if not bool(np.all((e0 > 0.0) & (e0 <= 1.0))):
                raise ValueError("logging_propensities must lie in (0, 1]")
        if self.treated is not None:
            f = np.asarray(self.treated).astype(bool)
            if f.size != n:
                raise ValueError("treated must match outcomes length")
            if not (f.any() and (~f).any()):
                raise ValueError("both arms must be present in `treated`")
        if not (self.has_msm or self.has_pivotality):
            raise ValueError(
                "supply at least one evidence source: logging_propensities (+ target_on/off) for "
                "the MSM layer, or treated + confounder_bins / mi_cap for the pivotality layer"
            )

    @property
    def has_msm(self) -> bool:
        """Whether the MSM sensitivity layer can run (logging propensities supplied)."""
        return self.logging_propensities is not None

    @property
    def has_pivotality(self) -> bool:
        """Whether the structural sign-robustness layer can run (binary arms + a channel bound)."""
        return self.treated is not None and (
            self.confounder_bins is not None or self.mi_cap is not None
        )

    @classmethod
    def from_binary(
        cls,
        outcomes: Sequence[float],
        treated: Sequence[int],
        *,
        propensities: Sequence[float] | None = None,
        confounder_bins: Sequence[int] | None = None,
        mi_cap: float | None = None,
    ) -> PolicyValueContrast:
        """The raw-logs case: one-hot arms ``pi_on = 1{treated}``, ``pi_off = 1{control}``.

        Exactly the contrast :func:`causalrl.certify_decision` builds internally. The MSM layer runs
        only when ``propensities`` are given; the pivotality layer runs when ``confounder_bins`` or
        ``mi_cap`` is given.
        """
        f = np.asarray(treated).astype(float)
        on = f.tolist() if propensities is not None else None
        off = (1.0 - f).tolist() if propensities is not None else None
        return cls(
            outcomes=outcomes,
            logging_propensities=propensities,
            target_on=on,
            target_off=off,
            treated=list(treated),
            confounder_bins=confounder_bins,
            mi_cap=mi_cap,
        )


class DecisionCertificate(NamedTuple):
    """Result of :func:`certify_decision`.

    ``certified`` is the headline: is the naive (logged) decision robust to hidden confounding,
    by the strongest layer that ran? When the structural/measured layer ran it carries its
    one-sided guarantee (no confounder consistent with the supplied information can flip the
    sign); otherwise it reports whether the MSM layer found the decision robust up to ``gamma_max``.
    When the finite-sample gate also ran (:func:`causalrl.certify_policy` with ``alpha``),
    ``certified`` requires it too and ``conformal_lcb`` reports the bound it gated on.
    The component fields and ``summary`` make the exact guarantee explicit.
    """

    decision: str  # "prefer action 1" | "prefer action 0" | "indifferent" (sign of naive_contrast)
    naive_contrast: float  # E[Y | F=1] - E[Y | F=0]
    certified: bool
    pivotality: PivotalityCertificate | None  # structural/measured sign-robustness layer, if run
    tipping_gamma: float | None  # MSM odds-ratio at which the decision tips; None if not run/robust
    msm_certified: bool | None  # MSM layer robust to gamma_max? None if the MSM layer did not run
    summary: str
    # Distribution-free lower bound on a fresh return under the policy under test, from the
    # conformal gate; None when that gate did not run. A single return, not E[return].
    conformal_lcb: float | None = None

    def __str__(self) -> str:
        return self.summary

    @property
    def recommendation(self) -> str:
        """Verdict-based action, resolving the naive-vs-adjusted footgun.

        ``"act"`` iff the naive :attr:`decision` is certified robust to hidden confounding by the
        strongest layer that ran; otherwise ``"abstain"``. Read THIS, not :attr:`decision`, to
        decide whether to act — :attr:`decision` is the (possibly confounded) hypothesis under
        test, not the recommendation.
        """
        return "act" if self.certified else "abstain"

    def to_certificate(self) -> Certificate:
        """This verdict as a unified :class:`~causalrl.certify.Certificate` (a ``BOUNDED`` view)."""
        assumptions: list[Assumption] = []
        if self.tipping_gamma is not None or self.msm_certified is not None:
            msm: dict[str, Any] = {
                "tipping_gamma": self.tipping_gamma,
                "msm_certified": self.msm_certified,
            }
            assumptions.append(Assumption("MSM", msm))
        if self.pivotality is not None:
            mi: dict[str, Any] = {
                "mi_flip": self.pivotality.mi_flip,
                "mi_measured": self.pivotality.mi_measured,
            }
            assumptions.append(
                Assumption("mi-cap", mi, checkable=self.pivotality.mi_measured is not None)
            )
        if self.conformal_lcb is not None:
            assumptions.append(
                Assumption(
                    "weighted-exchangeability",
                    {"conformal_lcb": self.conformal_lcb},
                    checkable=False,
                )
            )
        # Which layer refused? The confounding layer's own verdict, exactly as certify_estimate
        # computes it — so a decision refused only by the finite-sample gate is not mislabelled
        # "not robust to confounding".
        confounding_ok = (
            self.pivotality.certified if self.pivotality is not None else bool(self.msm_certified)
        )
        return Certificate(
            claim=self.summary,
            estimand=EstimandSpec(query="policy_value", target="mean"),
            kind=Kind.BOUNDED,
            value=self.naive_contrast,
            alpha=None,
            assumptions=tuple(assumptions),
            method="certify_decision",
            witness=None,
            # recommendation == "act" iff certified; abstain surfaces as a hedge.
            hedge=(
                None
                if self.certified
                else Hedge(
                    "not-robust-to-confounding" if not confounding_ok else "downside-not-certified",
                    {
                        "decision": self.decision,
                        "tipping_gamma": self.tipping_gamma,
                        "conformal_lcb": self.conformal_lcb,
                    },
                )
            ),
            provenance=Provenance.create(),
        )


def certify_estimate(
    estimate: PolicyValueContrast,
    *,
    gamma_max: float = 10.0,
    labels: tuple[str, str] = ("pi_on", "pi_off"),
) -> DecisionCertificate:
    """Certify whether an off-policy value contrast's sign is robust to hidden confounding.

    Runs the MSM tipping layer over the general ``V(pi_on) - V(pi_off)`` contribution bound when
    ``estimate`` carries logging propensities, and the structural pivotality layer when it carries a
    binary-arm reduction (``treated`` + ``confounder_bins`` / ``mi_cap``). Returns the same
    :class:`DecisionCertificate` as :func:`certify_decision`; ``labels`` names the two policies in
    the verdict (``labels[0]`` when the contrast is positive).

    Honest scope: the MSM sensitivity is on the logging propensities (sharp when the two target
    supports are disjoint, valid-but-conservative otherwise); the pivotality layer is defined only
    for the binary-arm contrast. No sensitivity claim is made for arbitrary outcome-model
    estimators.
    """
    y = np.asarray(estimate.outcomes, dtype=float)

    treated = estimate.treated
    pivot: PivotalityCertificate | None = None
    if treated is not None and (
        estimate.confounder_bins is not None or estimate.mi_cap is not None
    ):
        pivot = pivotality_certificate(
            estimate.outcomes, treated, estimate.confounder_bins, mi_cap=estimate.mi_cap
        )

    if treated is not None:
        fb = np.asarray(treated).astype(bool)
        naive = float(y[fb].mean() - y[~fb].mean())
    else:
        naive = 0.0  # replaced from the MSM point below (a target-only contrast always has MSM)

    g_tip: float | None = None
    msm_certified: bool | None = None
    logging_propensities = estimate.logging_propensities
    if logging_propensities is not None:
        on, off = estimate.target_on, estimate.target_off
        assert on is not None and off is not None  # guaranteed by PolicyValueContrast.__post_init__
        outcomes = estimate.outcomes
        e0_l, on_l, off_l = list(logging_propensities), list(on), list(off)

        def _band(g: float) -> Interval:
            return msm_contribution_bounds(outcomes, e0_l, on_l, off_l, gamma=g)

        if treated is None:
            naive = float(_band(1.0).lower)
        g_tip = tipping_gamma(_band, reference=0.0, gamma_max=gamma_max)
        msm_certified = g_tip is None

    decision = (
        f"prefer {labels[0]}"
        if naive > 0
        else f"prefer {labels[1]}"
        if naive < 0
        else "indifferent"
    )
    certified = pivot.certified if pivot is not None else bool(msm_certified)
    summary = _summarise(decision, naive, pivot, g_tip, msm_certified, gamma_max)
    return DecisionCertificate(
        decision=decision,
        naive_contrast=naive,
        certified=certified,
        pivotality=pivot,
        tipping_gamma=g_tip,
        msm_certified=msm_certified,
        summary=summary,
    )


def certify_decision(
    rewards: Sequence[float] | None = None,
    actions: Sequence[int] | None = None,
    *,
    confounder_bins: Sequence[int] | None = None,
    mi_cap: float | None = None,
    propensities: Sequence[float] | None = None,
    gamma_max: float = 10.0,
    estimate: PolicyValueContrast | None = None,
) -> DecisionCertificate:
    """Certify whether a binary decision from confounded logs is robust to hidden confounding.

    ``rewards`` are the logged rewards ``Y_i``; ``actions`` is the binary arm indicator (1 = the
    arm under test, 0 = baseline). Each supplied sequence must have one entry per reward.
    The naive decision is the sign of the logged contrast
    ``E[Y | F=1] - E[Y | F=0]``. Supply at least one evidence source — they compose:

    * ``confounder_bins`` (a measured hidden variable ``Z``) or ``mi_cap`` (a structural cap on
      the information channel ``MI(I; Z)``) runs the **sign-robustness layer**
      (:func:`pivotality_certificate`): certifies iff no hidden confounder consistent with that
      information can flip the contrast's sign. One-sided — failure to certify is not evidence of
      a flip.
    * ``propensities`` (the nominal logging propensities ``e0(a_i | x_i)`` at the logged action)
      runs the **MSM tipping layer**: the smallest Tan odds-ratio ``Gamma`` at which the
      off-policy (IPS) value contrast band first includes zero (:func:`tipping_gamma` over the
      sharp one-hot :func:`msm_contribution_bounds`). ``tipping_gamma is None`` means the decision
      is robust to confounding at least as strong as ``gamma_max``.

    With informative propensities the MSM layer concerns the inverse-propensity-weighted
    off-policy contrast, which coincides with the raw logged contrast only under uniform logging.

    Alternatively pass a pre-built ``estimate`` (a :class:`PolicyValueContrast`, e.g. from an
    interop adapter) instead of raw ``rewards`` / ``actions``; the two forms are mutually
    exclusive and ``certify_decision(estimate=c)`` is exactly ``certify_estimate(c)``.
    """
    if estimate is not None:
        if rewards is not None or actions is not None:
            raise ValueError("pass either raw logs (rewards, actions) or estimate, not both")
        return certify_estimate(estimate, gamma_max=gamma_max)
    if rewards is None or actions is None:
        raise ValueError("pass rewards and actions (or a pre-built estimate)")
    n = len(rewards)
    for name, values in (
        ("actions", actions),
        ("confounder_bins", confounder_bins),
        ("propensities", propensities),
    ):
        if values is not None and len(values) != n:
            raise ValueError(f"{name} length ({len(values)}) must match rewards length ({n})")

    contrast = PolicyValueContrast.from_binary(
        rewards,
        actions,
        propensities=propensities,
        confounder_bins=confounder_bins,
        mi_cap=mi_cap,
    )
    return certify_estimate(contrast, gamma_max=gamma_max, labels=("action 1", "action 0"))


def _summarise(
    decision: str,
    naive: float,
    pivot: PivotalityCertificate | None,
    g_tip: float | None,
    msm_certified: bool | None,
    gamma_max: float,
) -> str:
    parts = [f"{decision} (naive contrast {naive:+.3f})."]
    if pivot is not None:
        if pivot.certified:
            parts.append(
                f"Sign-robust to hidden confounding: CERTIFIED "
                f"(omitted-variable bias ≤ {pivot.bias_bound:.3f} < |{naive:+.3f}|)."
            )
        else:
            parts.append(
                f"Sign-robust to hidden confounding: NOT certified "
                f"(bias bound {pivot.bias_bound:.3f} ≥ {abs(naive):.3f}; one-sided test, "
                "so this is not evidence of a flip)."
            )
    if msm_certified is not None:
        if msm_certified:
            parts.append(f"Off-policy (MSM) decision robust to confounding up to Γ={gamma_max:g}.")
        elif g_tip == 1.0:
            parts.append(
                "Off-policy (MSM) contrast already brackets zero at Γ=1 "
                "(no decision even without confounding)."
            )
        else:
            parts.append(
                f"Off-policy (MSM) decision tips at Γ≈{g_tip:.2f}: unmeasured confounding "
                "with at least that odds-ratio could overturn it."
            )
    return " ".join(parts)

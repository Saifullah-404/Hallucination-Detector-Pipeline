"""
src/confidence_fusion.py

Fuse NLI and similarity scores into a single confidence value, apply a
domain-specific penalty for extraordinary claims, and assign a final verdict.

The primary structured return type is the ``ClaimResult`` dataclass, which
carries every piece of information needed by downstream UI and evaluation code.
"""

from dataclasses import dataclass

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ---------------------------------------------------------------------------
# Dataclass: ClaimResult
# ---------------------------------------------------------------------------

@dataclass
class ClaimResult:
    """Fully scored result for a single extracted claim."""

    claim: str
    """The original claim string."""

    nli_label: str
    """Dominant NLI label: ENTAILMENT | NEUTRAL | CONTRADICTION."""

    nli_truth_score: float
    """Weighted NLI truth score in [0, 1]."""

    nli_p_entail: float
    """NLI probability of ENTAILMENT."""

    nli_p_neutral: float
    """NLI probability of NEUTRAL."""

    nli_p_contradict: float
    """NLI probability of CONTRADICTION."""

    similarity_score: float
    """Normalised semantic similarity score in [0, 1]."""

    raw_confidence: float
    """Fused confidence before any domain penalty."""

    confidence: float
    """Final confidence after domain penalty; used for verdict."""

    verdict: str
    """VERIFIED | UNCERTAIN | HALLUCINATED."""

    best_evidence: str
    """Evidence passage that yielded the best NLI truth score."""

    has_extraordinary_penalty: bool
    """True if a domain-specific penalty was applied to this claim."""

    color: str
    """Hex colour string for UI rendering."""


# ---------------------------------------------------------------------------
# Core fusion and penalty functions
# ---------------------------------------------------------------------------

def fuse(nli_score: float, sim_score: float) -> float:
    """Compute a weighted linear combination of NLI and similarity scores.

    Parameters
    ----------
    nli_score : NLI truth score in [0, 1].
    sim_score : Semantic similarity score in [0, 1].

    Returns
    -------
    float
        Fused confidence score rounded to 4 decimal places.
    """
    return round(config.NLI_WEIGHT * nli_score + config.SIM_WEIGHT * sim_score, 4)


def apply_domain_penalty(
    confidence: float, claim: str
) -> tuple[float, bool]:
    """Reduce confidence for claims containing extraordinary-domain keywords.

    Parameters
    ----------
    confidence : Raw fused confidence score.
    claim      : The claim string to inspect.

    Returns
    -------
    tuple[float, bool]
        (penalised_confidence, penalty_applied).  penalised_confidence is
        clamped to a minimum of 0.0.
    """
    claim_lower = claim.lower()
    for keyword in config.EXTRAORDINARY_CLAIM_KEYWORDS:
        if keyword in claim_lower:
            penalised = max(0.0, confidence - config.EXTRAORDINARY_PENALTY)
            return round(penalised, 4), True
    return confidence, False


def get_verdict(confidence: float) -> tuple[str, str]:
    """Map a confidence score to a verdict label and UI colour.

    Parameters
    ----------
    confidence : Final confidence score in [0, 1].

    Returns
    -------
    tuple[str, str]
        (verdict, hex_colour) where verdict is one of
        ``VERIFIED``, ``UNCERTAIN``, or ``HALLUCINATED``.
    """
    if confidence >= config.VERIFIED_THRESHOLD:
        return "VERIFIED", config.COLOR_VERIFIED
    if confidence <= config.HALLUCINATED_THRESHOLD:
        return "HALLUCINATED", config.COLOR_HALLUCINATED
    return "UNCERTAIN", config.COLOR_UNCERTAIN


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_result(
    claim: str,
    nli_result: dict,
    sim_score: float,
) -> ClaimResult:
    """Construct a fully populated ``ClaimResult`` from scorer outputs.

    Parameters
    ----------
    claim      : The original claim string.
    nli_result : Dict returned by ``nli_scorer.score_claim``.
    sim_score  : Normalised similarity score from ``similarity_scorer``.

    Returns
    -------
    ClaimResult
    """
    nli_truth_score = nli_result.get("truth_score", 0.5)
    raw_confidence = fuse(nli_truth_score, sim_score)
    confidence, penalty_applied = apply_domain_penalty(raw_confidence, claim)
    verdict, color = get_verdict(confidence)

    return ClaimResult(
        claim=claim,
        nli_label=nli_result.get("label", "NEUTRAL"),
        nli_truth_score=nli_truth_score,
        nli_p_entail=nli_result.get("p_entail", 0.0),
        nli_p_neutral=nli_result.get("p_neutral", 1.0),
        nli_p_contradict=nli_result.get("p_contradict", 0.0),
        similarity_score=sim_score,
        raw_confidence=raw_confidence,
        confidence=confidence,
        verdict=verdict,
        best_evidence=nli_result.get("best_evidence", ""),
        has_extraordinary_penalty=penalty_applied,
        color=color,
    )


# ---------------------------------------------------------------------------
# Quick sanity-check when run as a script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Simulate a verified claim
    _nli_verified = {
        "label": "ENTAILMENT",
        "truth_score": 0.88,
        "p_entail": 0.88,
        "p_neutral": 0.09,
        "p_contradict": 0.03,
        "best_evidence": "Gravity Probe B was launched in April 2004.",
    }
    result_verified = build_result(
        "Gravity Probe B was launched in 2004.", _nli_verified, sim_score=0.82
    )
    print("Verified claim result:")
    print(result_verified)

    # Simulate a hallucinated claim with penalty
    _nli_hallucinated = {
        "label": "CONTRADICTION",
        "truth_score": 0.18,
        "p_entail": 0.05,
        "p_neutral": 0.13,
        "p_contradict": 0.82,
        "best_evidence": "",
    }
    result_hal = build_result(
        "DARPA launched a classified antigravity research program in 2019.",
        _nli_hallucinated,
        sim_score=0.3,
    )
    print("\nHallucinated claim result:")
    print(result_hal)

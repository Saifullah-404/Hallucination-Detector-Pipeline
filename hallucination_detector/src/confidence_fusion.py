"""
src/confidence_fusion.py  — v2.0

Fuse NLI and similarity scores into a single confidence value, apply a
domain-specific penalty for extraordinary claims, and assign a final verdict.

Changes from v1:
  - Entailment boost: +0.05 if any evidence shows p_entail > 0.75
  - Uses config.ENTAILMENT_BOOST and config.ENTAILMENT_BOOST_THRESHOLD
  - Confidence is capped at 1.0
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
    """NLI probability of ENTAILMENT (best passage)."""

    nli_p_neutral: float
    """NLI probability of NEUTRAL (best passage)."""

    nli_p_contradict: float
    """NLI probability of CONTRADICTION (best passage)."""

    nli_p_entail_max: float
    """Maximum entailment probability across all evidence passages."""

    similarity_score: float
    """Normalised semantic similarity score in [0, 1]."""

    raw_confidence: float
    """Fused confidence before any domain penalty."""

    confidence: float
    """Final confidence after domain penalty and boost; used for verdict."""

    verdict: str
    """VERIFIED | UNCERTAIN | HALLUCINATED."""

    best_evidence: str
    """Evidence passage that yielded the best NLI truth score."""

    has_extraordinary_penalty: bool
    """True if a domain-specific penalty was applied to this claim."""

    has_entailment_boost: bool
    """True if the strong-entailment boost was applied."""

    color: str
    """Hex colour string for UI rendering."""


# ---------------------------------------------------------------------------
# Core fusion functions
# ---------------------------------------------------------------------------

def fuse(nli_score: float, sim_score: float) -> float:
    """Compute weighted linear combination of NLI and similarity scores."""
    return round(config.NLI_WEIGHT * nli_score + config.SIM_WEIGHT * sim_score, 4)


def apply_entailment_boost(
    confidence: float, p_entail_max: float
) -> tuple:
    """Apply a small boost when a strong entailment signal is found."""
    if p_entail_max >= config.ENTAILMENT_BOOST_THRESHOLD:
        boosted = min(1.0, confidence + config.ENTAILMENT_BOOST)
        return round(boosted, 4), True
    return confidence, False


def apply_domain_penalty(
    confidence: float, claim: str
) -> tuple:
    """Reduce confidence for claims containing extraordinary-domain keywords."""
    claim_lower = claim.lower()
    for keyword in config.EXTRAORDINARY_CLAIM_KEYWORDS:
        if keyword in claim_lower:
            penalised = max(0.0, confidence - config.EXTRAORDINARY_PENALTY)
            return round(penalised, 4), True
    return confidence, False


def get_verdict(confidence: float) -> tuple:
    """Map a confidence score to a verdict label and UI colour."""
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
    """Construct a fully populated ClaimResult from scorer outputs."""

    nli_truth_score = nli_result.get("truth_score", 0.5)
    p_entail_max = nli_result.get("p_entail_max", nli_result.get("p_entail", 0.0))

    # Step 1: fuse NLI + similarity
    raw_confidence = fuse(nli_truth_score, sim_score)

    # Step 2: apply strong-entailment boost
    conf_after_boost, boost_applied = apply_entailment_boost(raw_confidence, p_entail_max)

    # Step 3: apply domain penalty (fringe claim keywords)
    final_confidence, penalty_applied = apply_domain_penalty(conf_after_boost, claim)

    # Step 4: assign verdict
    verdict, color = get_verdict(final_confidence)

    return ClaimResult(
        claim=claim,
        nli_label=nli_result.get("label", "NEUTRAL"),
        nli_truth_score=nli_truth_score,
        nli_p_entail=nli_result.get("p_entail", 0.0),
        nli_p_neutral=nli_result.get("p_neutral", 1.0),
        nli_p_contradict=nli_result.get("p_contradict", 0.0),
        nli_p_entail_max=p_entail_max,
        similarity_score=sim_score,
        raw_confidence=raw_confidence,
        confidence=final_confidence,
        verdict=verdict,
        best_evidence=nli_result.get("best_evidence", ""),
        has_extraordinary_penalty=penalty_applied,
        has_entailment_boost=boost_applied,
        color=color,
    )


# ---------------------------------------------------------------------------
# Quick sanity-check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _nli_verified = {
        "label": "ENTAILMENT",
        "truth_score": 0.88,
        "p_entail": 0.88,
        "p_neutral": 0.09,
        "p_contradict": 0.03,
        "p_entail_max": 0.88,
        "best_evidence": "Albert Einstein was born in Ulm, Germany on March 14, 1879.",
    }
    result_verified = build_result(
        "Albert Einstein was born on March 14, 1879.", _nli_verified, sim_score=0.82
    )
    print("Verified claim result:")
    print(f"  verdict={result_verified.verdict}, confidence={result_verified.confidence}")

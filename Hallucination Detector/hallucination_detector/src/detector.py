"""
src/detector.py

Main pipeline orchestrator for the AI Hallucination Detector.

``detect()``   — runs the full claim → evidence → score → verdict pipeline.
``summarise()``— aggregates a list of ClaimResult objects into a summary dict.
"""

import sys
import time
from typing import Dict, List, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.claim_extractor import extract_claims
from src.confidence_fusion import ClaimResult, build_result
from src.evidence_retriever import get_evidence
from src.nli_scorer import score_claim
from src.similarity_scorer import score_similarity


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def detect(
    text: str,
    claim_method: str = "spacy",
    retrieval_mode: str = "wikipedia",
    chromadb_collection=None,
    verbose: bool = False,
) -> List[ClaimResult]:
    """Run the end-to-end hallucination detection pipeline on *text*.

    Pipeline per claim:
      1. Extract claims from *text*.
      2. Retrieve evidence passages (Wikipedia or ChromaDB).
      3. Score with NLI (DeBERTa-v3).
      4. Score with semantic similarity.
      5. Fuse scores and assign a verdict.

    Parameters
    ----------
    text                : Source text (e.g. LLM output) to analyse.
    claim_method        : ``"spacy"`` or ``"gpt"`` — claim extraction strategy.
    retrieval_mode      : ``"wikipedia"`` or ``"chromadb"`` — evidence source.
    chromadb_collection : ChromaDB Collection object (needed when
                          retrieval_mode='chromadb').
    verbose             : If True, print per-claim progress to stdout.

    Returns
    -------
    List[ClaimResult]
        One result object per extracted claim.
    """
    results: List[ClaimResult] = []

    # Step 1 — extract claims
    try:
        claims = extract_claims(text, method=claim_method)
    except Exception as err:  # noqa: BLE001
        print(f"[detector] Claim extraction failed: {err}", file=sys.stderr)
        return results

    total = len(claims)
    if total == 0:
        print("[detector] No claims extracted from input text.")
        return results

    for idx, claim in enumerate(claims, 1):
        if verbose:
            preview = claim[:60] + ("..." if len(claim) > 60 else "")
            print(f"[detector] Processing claim {idx}/{total}: {preview}")

        # Step 2 — retrieve evidence
        try:
            evidences: List[str] = get_evidence(
                claim,
                mode=retrieval_mode,
                collection=chromadb_collection,
                top_k=5,
            )
        except Exception as err:  # noqa: BLE001
            print(f"[detector] Evidence retrieval failed for claim {idx}: {err}", file=sys.stderr)
            evidences = []

        # Step 3 — NLI scoring
        try:
            nli_result: Dict = score_claim(claim, evidences)
        except Exception as err:  # noqa: BLE001
            print(f"[detector] NLI scoring failed for claim {idx}: {err}", file=sys.stderr)
            nli_result = {
                "label": "NEUTRAL",
                "truth_score": 0.5,
                "best_evidence": "",
                "p_entail": 0.0,
                "p_neutral": 1.0,
                "p_contradict": 0.0,
            }

        # Step 4 — similarity scoring
        try:
            sim_score: float = score_similarity(claim, evidences)
        except Exception as err:  # noqa: BLE001
            print(f"[detector] Similarity scoring failed for claim {idx}: {err}", file=sys.stderr)
            sim_score = 0.5

        # Step 5 — confidence fusion & verdict
        try:
            result: ClaimResult = build_result(claim, nli_result, sim_score)
        except Exception as err:  # noqa: BLE001
            print(f"[detector] Fusion failed for claim {idx}: {err}", file=sys.stderr)
            continue

        results.append(result)

        if verbose:
            print(
                f"           → {result.verdict} | confidence={result.confidence:.3f} "
                f"| NLI={result.nli_label}"
            )

        # Respect Wikipedia rate limit
        time.sleep(0.2)

    return results


# ---------------------------------------------------------------------------
# Summarise results
# ---------------------------------------------------------------------------

def summarise(results: List[ClaimResult]) -> Dict:
    """Aggregate a list of ClaimResult objects into summary statistics.

    Parameters
    ----------
    results : Output of ``detect()``.

    Returns
    -------
    dict
        ``total_claims``, ``verified_count``, ``uncertain_count``,
        ``hallucinated_count``, ``overall_confidence``,
        ``hallucination_rate``, ``extraordinary_penalty_applied``.
    """
    total = len(results)
    if total == 0:
        return {
            "total_claims": 0,
            "verified_count": 0,
            "uncertain_count": 0,
            "hallucinated_count": 0,
            "overall_confidence": 0.0,
            "hallucination_rate": 0.0,
            "extraordinary_penalty_applied": 0,
        }

    verified = sum(1 for r in results if r.verdict == "VERIFIED")
    uncertain = sum(1 for r in results if r.verdict == "UNCERTAIN")
    hallucinated = sum(1 for r in results if r.verdict == "HALLUCINATED")
    overall_confidence = round(
        sum(r.confidence for r in results) / total, 4
    )
    hallucination_rate = round(hallucinated / total, 4)
    penalty_count = sum(1 for r in results if r.has_extraordinary_penalty)

    return {
        "total_claims": total,
        "verified_count": verified,
        "uncertain_count": uncertain,
        "hallucinated_count": hallucinated,
        "overall_confidence": overall_confidence,
        "hallucination_rate": hallucination_rate,
        "extraordinary_penalty_applied": penalty_count,
    }


# ---------------------------------------------------------------------------
# Quick end-to-end sanity-check when run as a script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _SAMPLE_TEXT = """
    NASA's Gravity Probe B satellite, launched in 2004, confirmed two predictions
    of Einstein's general theory of relativity to a precision of 0.28 percent.
    Eugene Podkletnov claimed in 1992 that a rotating superconducting ceramic disk
    reduced the weight of objects above it by approximately 2 percent.
    The Casimir effect, first predicted by Hendrik Casimir in 1948, produces
    measurable attractive forces between uncharged metallic plates in a vacuum
    due to quantum vacuum fluctuations.
    DARPA launched a classified antigravity research program in 2019 with a budget
    of 4.3 billion dollars.
    """

    print("=" * 60)
    print("AI Hallucination Detector — End-to-End Pipeline Test")
    print("=" * 60)

    detections = detect(_SAMPLE_TEXT, claim_method="spacy", retrieval_mode="wikipedia", verbose=True)
    summary = summarise(detections)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for key, value in summary.items():
        print(f"  {key}: {value}")

    print("\nPer-claim results:")
    for r in detections:
        print(f"  [{r.verdict}] {r.claim[:70]!r} (confidence={r.confidence:.3f})")

"""
src/nli_scorer.py

Score claim–evidence pairs using DeBERTa-v3 Natural Language Inference.

The NLI model treats the evidence as the *premise* and the claim as the
*hypothesis*, then returns probabilities for ENTAILMENT, NEUTRAL, and
CONTRADICTION.  These are combined into a single ``truth_score`` scalar.
"""

import sys
from typing import Dict, List

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ---------------------------------------------------------------------------
# Module-level model (loaded once, GPU-aware)
# ---------------------------------------------------------------------------
try:
    import torch
    from transformers import pipeline  # type: ignore

    _device = 0 if torch.cuda.is_available() else -1
    _nli_pipeline = pipeline(
        "text-classification",
        model=config.NLI_MODEL,
        top_k=None,
        device=_device,
    )
    print(
        f"[nli_scorer] Loaded NLI model '{config.NLI_MODEL}' "
        f"on {'GPU' if _device == 0 else 'CPU'}."
    )
except Exception as _model_err:  # noqa: BLE001
    print(
        f"[nli_scorer] Failed to load NLI model: {_model_err}",
        file=sys.stderr,
    )
    _nli_pipeline = None


# ---------------------------------------------------------------------------
# Helper: parse raw pipeline output into probability dict
# ---------------------------------------------------------------------------

def _parse_nli_output(raw: List[Dict]) -> Dict[str, float]:
    """Convert pipeline output list into a normalised probability dict.

    Handles both upper-case (ENTAILMENT) and lower-case (entailment) labels.
    """
    probs: Dict[str, float] = {"ENTAILMENT": 0.0, "NEUTRAL": 0.0, "CONTRADICTION": 0.0}
    for item in raw:
        label = item["label"].upper()
        score = float(item["score"])
        if label in probs:
            probs[label] = score
    return probs


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def score_single_pair(claim: str, evidence: str) -> Dict:
    """Score a single claim–evidence pair with the NLI model.

    The evidence is the premise and the claim is the hypothesis.

    Parameters
    ----------
    claim    : The factual claim to evaluate.
    evidence : The evidence passage to compare against.

    Returns
    -------
    dict with keys: label, truth_score, p_entail, p_neutral, p_contradict
    """
    _neutral_fallback = {
        "label": "NEUTRAL",
        "truth_score": 0.5,
        "p_entail": 0.0,
        "p_neutral": 1.0,
        "p_contradict": 0.0,
    }

    if _nli_pipeline is None:
        print("[nli_scorer] NLI pipeline unavailable.", file=sys.stderr)
        return _neutral_fallback

    try:
        # evidence = premise, claim = hypothesis
        input_text = f"{evidence} [SEP] {claim}"
        raw_results = _nli_pipeline(
            input_text,
            truncation=True,
            max_length=512,
        )

        # pipeline with top_k=None returns a list of dicts
        if isinstance(raw_results, list) and len(raw_results) > 0:
            # May be nested: [[{label, score}, ...]] or [{label, score}, ...]
            if isinstance(raw_results[0], list):
                raw_results = raw_results[0]

        probs = _parse_nli_output(raw_results)

        p_entail = probs["ENTAILMENT"]
        p_neutral = probs["NEUTRAL"]
        p_contradict = probs["CONTRADICTION"]

        # Weighted truth score: entailment=1.0, neutral=0.5, contradiction=0.0
        truth_score = round(
            p_entail * 1.0 + p_neutral * 0.5 + p_contradict * 0.0, 4
        )

        # Determine dominant label
        dominant = max(probs, key=lambda k: probs[k])

        return {
            "label": dominant,
            "truth_score": truth_score,
            "p_entail": round(p_entail, 4),
            "p_neutral": round(p_neutral, 4),
            "p_contradict": round(p_contradict, 4),
        }

    except Exception as err:  # noqa: BLE001
        print(f"[nli_scorer] Scoring error: {err}", file=sys.stderr)
        return _neutral_fallback


def score_claim(claim: str, evidences: List[str]) -> Dict:
    """Score a claim against a list of evidence passages.

    Selects the single best evidence passage (highest truth_score) and
    returns its full scoring result alongside the evidence text.

    Parameters
    ----------
    claim     : The factual claim to evaluate.
    evidences : List of evidence passages (may be empty).

    Returns
    -------
    dict with keys: label, truth_score, p_entail, p_neutral, p_contradict,
                    best_evidence
    """
    if not evidences:
        return {
            "label": "NEUTRAL",
            "truth_score": 0.5,
            "best_evidence": "",
            "p_entail": 0.0,
            "p_neutral": 1.0,
            "p_contradict": 0.0,
        }

    best_result: Dict = {}
    best_score: float = -1.0
    best_evidence_text: str = ""

    for evidence in evidences:
        result = score_single_pair(claim, evidence)
        if result["truth_score"] > best_score:
            best_score = result["truth_score"]
            best_result = result
            best_evidence_text = evidence

    best_result["best_evidence"] = best_evidence_text
    return best_result


# ---------------------------------------------------------------------------
# Quick sanity-check when run as a script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _TRUE_CLAIM = (
        "Gravity Probe B, launched in 2004, confirmed the geodetic effect "
        "and frame-dragging as predicted by general relativity."
    )
    _TRUE_EVIDENCE = (
        "Gravity Probe B (GP-B) is a satellite-based mission which measured two "
        "aspects of Einstein's general theory of relativity about the nature of "
        "gravity. The experiment was launched on 20 April 2004 on a Delta II rocket."
    )

    _FALSE_CLAIM = "NASA confirmed that the Moon is made entirely of green cheese."
    _FALSE_EVIDENCE = (
        "The Moon is Earth's only natural satellite. Its surface is composed of "
        "rocks and dust, including silicate minerals and impact melt breccias."
    )

    print("=== True claim test ===")
    res = score_single_pair(_TRUE_CLAIM, _TRUE_EVIDENCE)
    print(res)

    print("\n=== False claim test ===")
    res2 = score_single_pair(_FALSE_CLAIM, _FALSE_EVIDENCE)
    print(res2)

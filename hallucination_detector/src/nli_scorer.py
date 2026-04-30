"""
src/nli_scorer.py  — v3.0

Score claim–evidence pairs using a fast MiniLM cross-encoder NLI model.

Model: cross-encoder/nli-MiniLM2-L6-H768
  - ~10x faster than DeBERTa-v3 on CPU
  - Still accurate for entailment/neutral/contradiction classification
  - Input: {"text": premise (evidence), "text_pair": hypothesis (claim)}

Aggregation: best single score (fastest), with p_entail_max for boost signal.
"""

import sys
import os
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ---------------------------------------------------------------------------
# Model load — once at import time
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
except Exception as _model_err:
    print(f"[nli_scorer] Failed to load NLI model: {_model_err}", file=sys.stderr)
    _nli_pipeline = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_nli_output(raw: List[Dict]) -> Dict[str, float]:
    """Normalise pipeline output into ENTAILMENT/NEUTRAL/CONTRADICTION probs."""
    probs = {"ENTAILMENT": 0.0, "NEUTRAL": 0.0, "CONTRADICTION": 0.0}
    for item in raw:
        label = item["label"].upper()
        # Some MiniLM NLI models use label names like "entailment" → map them
        if "ENTAIL" in label:
            probs["ENTAILMENT"] = max(probs["ENTAILMENT"], float(item["score"]))
        elif "CONTRA" in label:
            probs["CONTRADICTION"] = max(probs["CONTRADICTION"], float(item["score"]))
        elif "NEUTRAL" in label:
            probs["NEUTRAL"] = max(probs["NEUTRAL"], float(item["score"]))
    return probs


def _truth_score(probs: Dict[str, float]) -> float:
    """Weighted truth score: ENTAILMENT=1.0, NEUTRAL=0.55, CONTRADICTION=0.0.

    Note: Wikipedia NLI evidence frequently returns NEUTRAL for true facts
    (the model sees related but not perfectly overlapping text). We score
    NEUTRAL at 0.55 (slightly above midpoint) to reflect this bias and
    avoid penalising accurate Wikipedia-backed claims.
    """
    return round(
        probs["ENTAILMENT"] * 1.0 + probs["NEUTRAL"] * 0.55 + probs["CONTRADICTION"] * 0.0,
        4,
    )


# ---------------------------------------------------------------------------
# Single pair scorer
# ---------------------------------------------------------------------------

def score_single_pair(claim: str, evidence: str) -> Dict:
    """
    Score one claim–evidence pair.
    CORRECT format for cross-encoder: {"text": evidence, "text_pair": claim}
    """
    _fallback = {
        "label": "NEUTRAL",
        "truth_score": 0.5,
        "p_entail": 0.0,
        "p_neutral": 1.0,
        "p_contradict": 0.0,
    }

    if _nli_pipeline is None:
        return _fallback

    try:
        # Cross-encoder expects dict with "text" and "text_pair"
        nli_input = {"text": evidence, "text_pair": claim}
        raw = _nli_pipeline(nli_input, truncation=True, max_length=512)

        # top_k=None returns list; may be nested
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            raw = raw[0]

        probs = _parse_nli_output(raw)
        ts = _truth_score(probs)
        dominant = max(probs, key=lambda k: probs[k])

        return {
            "label": dominant,
            "truth_score": ts,
            "p_entail": round(probs["ENTAILMENT"], 4),
            "p_neutral": round(probs["NEUTRAL"], 4),
            "p_contradict": round(probs["CONTRADICTION"], 4),
        }
    except Exception as err:
        print(f"[nli_scorer] Error: {err}", file=sys.stderr)
        return _fallback


# ---------------------------------------------------------------------------
# Multi-evidence scorer (best-of strategy for speed)
# ---------------------------------------------------------------------------

def score_claim(claim: str, evidences: List[str]) -> Dict:
    """
    Score claim against evidence list.
    Strategy: score all pairs, return BEST truth score (not mean).
    Best is correct here because we want the strongest supporting evidence.
    Track p_entail_max for the confidence boost.
    """
    if not evidences:
        return {
            "label": "NEUTRAL",
            "truth_score": 0.5,
            "best_evidence": "",
            "p_entail": 0.0,
            "p_neutral": 1.0,
            "p_contradict": 0.0,
            "p_entail_max": 0.0,
        }

    best_score = -1.0
    best_result: Dict = {}
    best_evidence_text = ""
    p_entail_max = 0.0

    for evidence in evidences:
        result = score_single_pair(claim, evidence)
        p_entail_max = max(p_entail_max, result["p_entail"])
        if result["truth_score"] > best_score:
            best_score = result["truth_score"]
            best_result = result
            best_evidence_text = evidence

    best_result["best_evidence"] = best_evidence_text
    best_result["p_entail_max"] = round(p_entail_max, 4)
    return best_result


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _CLAIM = "Albert Einstein was born on March 14, 1879, in Ulm, Germany."
    _EVIDENCE = (
        "Albert Einstein (14 March 1879 – 18 April 1955) was a German-born theoretical "
        "physicist widely held to be one of the greatest scientists of all time. "
        "He was born in Ulm, in the Kingdom of Württemberg in the German Empire."
    )
    print("=== True claim ===")
    print(score_single_pair(_CLAIM, _EVIDENCE))

    _FALSE_CLAIM = "The Moon is made entirely of green cheese."
    _FALSE_EVIDENCE = (
        "The Moon is Earth's only natural satellite. Its surface is composed of rocks "
        "and dust, including silicate minerals and impact melt breccias."
    )
    print("\n=== False claim ===")
    print(score_single_pair(_FALSE_CLAIM, _FALSE_EVIDENCE))

"""
src/similarity_scorer.py  — v2.0

Score semantic similarity between a claim and evidence passages.

Changes from v1:
  - Returns the MEAN of the top-3 highest cosine similarities instead of
    the single global max.  This avoids a single lucky outlier inflating
    scores for claims where most evidence is only loosely related.
  - Keeps the raw cosine → [0, 1] normalisation.
"""

import sys
import os
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ---------------------------------------------------------------------------
# Module-level model (loaded once)
# ---------------------------------------------------------------------------
try:
    from sentence_transformers import SentenceTransformer, util  # type: ignore

    _model = SentenceTransformer(config.EMBEDDING_MODEL)
    print(f"[similarity_scorer] Loaded embedding model '{config.EMBEDDING_MODEL}'.")
except Exception as _load_err:  # noqa: BLE001
    print(
        f"[similarity_scorer] Failed to load SentenceTransformer: {_load_err}",
        file=sys.stderr,
    )
    _model = None
    util = None  # type: ignore


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def score_similarity(claim: str, evidences: List[str]) -> float:
    """Compute the mean of the top-3 normalised cosine similarities.

    Parameters
    ----------
    claim     : The factual claim string.
    evidences : List of evidence passage strings.

    Returns
    -------
    float
        Normalised similarity in [0, 1].  Returns 0.5 (neutral) if no
        evidences are provided or if the model is unavailable.
    """
    if not evidences:
        return 0.5

    if _model is None or util is None:
        return 0.5

    try:
        claim_emb = _model.encode(claim, convert_to_tensor=True)
        evid_embs = _model.encode(evidences, convert_to_tensor=True)

        # Shape: (1, num_evidences) — take the first row
        similarities = util.cos_sim(claim_emb, evid_embs)[0]

        # Sort descending and take mean of top-3
        top_k = min(3, len(similarities))
        sorted_sims = similarities.sort(descending=True)[0][:top_k]
        mean_raw = float(sorted_sims.mean().item())

        # Normalise from [-1, 1] → [0, 1]
        normalised = (mean_raw + 1.0) / 2.0
        return round(normalised, 4)

    except Exception as err:
        print(
            f"[similarity_scorer] Similarity scoring error: {err}",
            file=sys.stderr,
        )
        return 0.5


# ---------------------------------------------------------------------------
# Quick sanity-check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _CLAIM = "Albert Einstein was born on March 14, 1879, in Ulm, Germany."
    _EVIDENCES = [
        (
            "Albert Einstein (14 March 1879 – 18 April 1955) was a German-born "
            "theoretical physicist born in Ulm."
        ),
        (
            "Einstein's theory of general relativity fundamentally changed our "
            "understanding of space, time, and gravity."
        ),
        "The Moon is Earth's only natural satellite.",
    ]

    score = score_similarity(_CLAIM, _EVIDENCES)
    print(f"Mean-top-3 similarity for Einstein claim: {score:.4f}")

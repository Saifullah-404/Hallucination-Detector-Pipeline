"""
src/similarity_scorer.py

Score semantic similarity between a claim and evidence passages using
sentence-transformers.  The raw cosine similarity is normalised to the
[0, 1] range and the maximum across all evidence passages is returned.
"""

import sys
from typing import List

import sys
import os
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
    """Compute the maximum normalised cosine similarity between *claim* and *evidences*.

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
        print(
            "[similarity_scorer] SentenceTransformer unavailable; returning 0.5.",
            file=sys.stderr,
        )
        return 0.5

    try:
        claim_emb = _model.encode(claim, convert_to_tensor=True)
        evid_embs = _model.encode(evidences, convert_to_tensor=True)

        # Shape: (1, num_evidences) — take the first row
        similarities = util.cos_sim(claim_emb, evid_embs)[0]

        # Take the maximum raw cosine similarity
        max_raw = float(similarities.max().item())

        # Normalise from [-1, 1] → [0, 1]
        normalised = (max_raw + 1.0) / 2.0
        return round(normalised, 4)

    except Exception as err:  # noqa: BLE001
        print(
            f"[similarity_scorer] Similarity scoring error: {err}",
            file=sys.stderr,
        )
        return 0.5


# ---------------------------------------------------------------------------
# Quick sanity-check when run as a script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _CLAIM = "Gravity Probe B confirmed frame-dragging in 2004."
    _EVIDENCES = [
        (
            "Gravity Probe B is a spacecraft-based experiment that confirmed "
            "two aspects of Einstein's general theory of relativity, including "
            "the geodetic effect and frame-dragging, launched in 2004."
        ),
        (
            "The Moon is Earth's only natural satellite and has a much weaker "
            "gravitational field than Earth."
        ),
    ]

    score = score_similarity(_CLAIM, _EVIDENCES)
    print(f"Similarity score for true claim vs. relevant evidence: {score}")

    _FALSE_CLAIM = "The Moon is made entirely of green cheese."
    score_false = score_similarity(_FALSE_CLAIM, _EVIDENCES)
    print(f"Similarity score for false claim vs. unrelated evidence: {score_false}")

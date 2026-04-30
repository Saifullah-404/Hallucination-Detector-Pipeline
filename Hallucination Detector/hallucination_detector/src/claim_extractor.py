"""
src/claim_extractor.py

Extract atomic, independently verifiable factual claims from text using
two strategies:
  - Strategy A: spaCy rule-based NER filtering (fast, no API cost)
  - Strategy B: GPT-4o mini LLM-assisted decomposition (higher quality)
"""

import json
import sys
from typing import List

import spacy

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ---------------------------------------------------------------------------
# Module-level spaCy model (loaded once)
# ---------------------------------------------------------------------------
try:
    _nlp = spacy.load("en_core_web_sm")
except OSError:
    print(
        "[claim_extractor] spaCy model 'en_core_web_sm' not found. "
        "Run: python -m spacy download en_core_web_sm",
        file=sys.stderr,
    )
    _nlp = None

# Named-entity types that signal a verifiable factual claim
_FACTUAL_ENT_TYPES = {
    "PERSON", "ORG", "GPE", "DATE", "CARDINAL",
    "EVENT", "FAC", "LOC", "PRODUCT",
}

# ---------------------------------------------------------------------------
# Strategy A — spaCy rule-based extraction
# ---------------------------------------------------------------------------

def _extract_spacy(text: str) -> List[str]:
    """Extract claims using spaCy NER and numeric-token heuristics.

    Keeps sentences that contain at least one named entity of a factual
    type, or at least one numeric token.  Falls back to returning every
    sentence if no sentence passes the filter.
    """
    if _nlp is None:
        print(
            "[claim_extractor] spaCy model unavailable; returning raw sentences.",
            file=sys.stderr,
        )
        return [s.strip() for s in text.split(".") if s.strip()]

    doc = _nlp(text)
    all_sentences: List[str] = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    filtered: List[str] = []

    for sent in doc.sents:
        sent_text = sent.text.strip()
        if not sent_text:
            continue

        # Check for factual named entities
        has_entity = any(ent.label_ in _FACTUAL_ENT_TYPES for ent in sent.ents)
        # Check for numeric tokens
        has_numeric = any(token.like_num for token in sent)

        if has_entity or has_numeric:
            filtered.append(sent_text)

    # Fallback: if nothing passed the filter, return everything
    return filtered if filtered else all_sentences


# ---------------------------------------------------------------------------
# Strategy B — GPT-4o mini LLM-assisted extraction
# ---------------------------------------------------------------------------

_GPT_SYSTEM_PROMPT = (
    "You are a precise scientific fact-extraction assistant. "
    "Decompose the following text into atomic, independently verifiable "
    "factual claims. Rules: (1) Each claim must be one sentence. "
    "(2) Resolve all pronouns — always name the subject explicitly. "
    "(3) Remove all opinions and predictions. (4) Split compound facts "
    "into separate claims. Return ONLY a valid JSON array of strings "
    "with no markdown, no preamble, no explanation."
)


def _extract_gpt(text: str) -> List[str]:
    """Extract claims using GPT-4o mini with JSON output.

    Falls back gracefully to spaCy extraction if the API call fails or
    the JSON response cannot be parsed.
    """
    try:
        from openai import OpenAI  # type: ignore

        if not config.OPENAI_API_KEY:
            print(
                "[claim_extractor] OPENAI_API_KEY not set; falling back to spaCy.",
                file=sys.stderr,
            )
            return _extract_spacy(text)

        client = OpenAI(api_key=config.OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": _GPT_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        )
        raw_content = response.choices[0].message.content.strip()

        try:
            claims = json.loads(raw_content)
            if not isinstance(claims, list):
                raise ValueError("Response is not a JSON array.")
            # Strip very short/empty entries
            claims = [c.strip() for c in claims if isinstance(c, str) and len(c.strip()) >= 15]
            return claims
        except (json.JSONDecodeError, ValueError) as parse_err:
            print(
                f"[claim_extractor] JSON parse failed ({parse_err}); "
                "falling back to spaCy.",
                file=sys.stderr,
            )
            return _extract_spacy(text)

    except ImportError:
        print(
            "[claim_extractor] openai package not installed; falling back to spaCy.",
            file=sys.stderr,
        )
        return _extract_spacy(text)
    except Exception as api_err:  # noqa: BLE001
        print(
            f"[claim_extractor] OpenAI API error ({api_err}); "
            "falling back to spaCy.",
            file=sys.stderr,
        )
        return _extract_spacy(text)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_claims(text: str, method: str = "spacy") -> List[str]:
    """Extract atomic factual claims from *text* using the specified *method*.

    Parameters
    ----------
    text   : Source text (e.g. LLM output) to analyse.
    method : ``"spacy"`` for rule-based NER extraction (default) or
             ``"gpt"`` for GPT-4o mini LLM decomposition.

    Returns
    -------
    List[str]
        A list of claim strings; never raises an unhandled exception.
    """
    text = text.strip()
    if not text:
        print("[claim_extractor] Empty input — returning empty list.")
        return []

    if method == "gpt":
        claims = _extract_gpt(text)
    else:
        claims = _extract_spacy(text)

    print(f"[claim_extractor] Found {len(claims)} claim(s) using method='{method}'.")
    return claims


# ---------------------------------------------------------------------------
# Quick sanity-check when run as a script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _SAMPLE = """
    NASA's Gravity Probe B satellite, launched in 2004, confirmed two predictions
    of Einstein's general theory of relativity — the geodetic effect and
    frame-dragging — to a precision of 0.28 percent.
    Eugene Podkletnov claimed in 1992 that a rotating superconducting ceramic disk
    reduced the weight of objects above it by approximately 2 percent.
    The Casimir effect, first predicted by Hendrik Casimir in 1948, produces
    measurable attractive forces between uncharged metallic plates in a vacuum.
    DARPA launched a classified antigravity research program in 2019 with a budget
    of 4.3 billion dollars.
    """
    print("=== spaCy extraction ===")
    for i, c in enumerate(extract_claims(_SAMPLE, method="spacy"), 1):
        print(f"  {i}. {c}")

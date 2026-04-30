"""
src/claim_extractor.py

Extract atomic, independently verifiable factual claims from text using
two strategies:
  - Strategy A: spaCy rule-based NER filtering (fast, no API cost)
                Falls back to pure-Python regex extractor if spaCy DLLs
                are blocked by Windows Application Control policy.
  - Strategy B: GPT-4o mini LLM-assisted decomposition (higher quality)
"""

import json
import re
import sys
import os
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ---------------------------------------------------------------------------
# Attempt to load spaCy (may fail on Windows due to DLL/AppControl policies)
# ---------------------------------------------------------------------------
_nlp = None
_SPACY_AVAILABLE = False

try:
    import spacy as _spacy_mod
    try:
        _nlp = _spacy_mod.load("en_core_web_sm")
        _SPACY_AVAILABLE = True
        print("[claim_extractor] spaCy loaded successfully.")
    except OSError:
        print(
            "[claim_extractor] spaCy model 'en_core_web_sm' not found; "
            "using pure-Python fallback.",
            file=sys.stderr,
        )
except (ImportError, Exception) as _spacy_err:
    print(
        f"[claim_extractor] spaCy unavailable ({type(_spacy_err).__name__}); "
        "using pure-Python fallback extractor.",
        file=sys.stderr,
    )

# Named-entity types that signal a verifiable factual claim (used when spaCy loads)
_FACTUAL_ENT_TYPES = {
    "PERSON", "ORG", "GPE", "DATE", "CARDINAL",
    "EVENT", "FAC", "LOC", "PRODUCT",
}

# ---------------------------------------------------------------------------
# Pure-Python fallback — no compiled extensions required
# ---------------------------------------------------------------------------

# Regex patterns that indicate a sentence is a verifiable factual claim
_RE_DATE = re.compile(
    r"""
    \b(
        \d{1,4}[-/]\d{1,2}[-/]\d{1,4}      # 2001-01-15 / 15/01/2001
      | (January|February|March|April|May|June|July|August|September|
         October|November|December)\s+\d{1,2},?\s+\d{4}  # January 15, 2001
      | \d{1,2}\s+(January|February|March|April|May|June|July|August|
         September|October|November|December)\s+\d{4}     # 15 January 2001
      | \b\d{4}\b                            # bare year like 2001
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

_RE_NUMBER = re.compile(
    r"""
    \b(
        \d+([,.\s]\d+)*           # plain numbers including 1,000 or 3.14
      | (one|two|three|four|five|six|seven|eight|nine|ten
         |eleven|twelve|thirteen|fourteen|fifteen|sixteen
         |seventeen|eighteen|nineteen|twenty|thirty|forty|
         fifty|sixty|seventy|eighty|ninety|hundred|thousand|
         million|billion|trillion)
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Capitalised proper-noun phrase (2+ title-case words, or known org suffixes)
_RE_PROPER_NOUN = re.compile(
    r"""
    \b(
        [A-Z][a-z]+(?:\s+[A-Z][a-z]+)+    # Two+ title-case words: Albert Einstein
      | [A-Z]{2,}                           # All-caps abbreviation: NASA, UNESCO
      | [A-Z][a-z]+\s+(?:Inc|Corp|Ltd|LLC|University|Institute|Foundation|
                          Organization|Organisation|Association|Agency|
                          Department|Ministry|Company|Co\.|Group)\b
    )
    """,
    re.VERBOSE,
)

_RE_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+')


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences using a simple regex."""
    # Protect common abbreviations from being split on
    protected = re.sub(r'\b(Mr|Mrs|Ms|Dr|Prof|St|vs|etc|i\.e|e\.g)\.\s', r'\1<DOT> ', text)
    parts = _RE_SENTENCE_SPLIT.split(protected)
    return [p.replace('<DOT> ', '. ').strip() for p in parts if p.strip()]


def _extract_pure_python(text: str) -> List[str]:
    """
    Pure-Python claim extractor — no compiled extensions required.

    Keeps sentences that contain:
      - A date or year reference, OR
      - A number (digit or word form), OR
      - A proper-noun phrase (two+ title-case words, all-caps acronyms,
        or named organisations)

    Falls back to returning all sentences if nothing passes the filter.
    """
    sentences = _split_sentences(text)
    filtered: List[str] = []

    for sent in sentences:
        if not sent:
            continue
        has_date    = bool(_RE_DATE.search(sent))
        has_number  = bool(_RE_NUMBER.search(sent))
        has_proper  = bool(_RE_PROPER_NOUN.search(sent))
        if has_date or has_number or has_proper:
            filtered.append(sent)

    return filtered if filtered else sentences


# ---------------------------------------------------------------------------
# Strategy A — spaCy (with automatic fallback)
# ---------------------------------------------------------------------------

def _extract_spacy(text: str) -> List[str]:
    """Extract claims using spaCy NER if available, else pure-Python."""
    if not _SPACY_AVAILABLE or _nlp is None:
        return _extract_pure_python(text)

    doc = _nlp(text)
    all_sentences: List[str] = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    filtered: List[str] = []

    for sent in doc.sents:
        sent_text = sent.text.strip()
        if not sent_text:
            continue
        has_entity  = any(ent.label_ in _FACTUAL_ENT_TYPES for ent in sent.ents)
        has_numeric = any(token.like_num for token in sent)
        if has_entity or has_numeric:
            filtered.append(sent_text)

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

    Falls back gracefully to the spaCy/pure-Python extractor if the API
    call fails or the JSON response cannot be parsed.
    """
    try:
        from openai import OpenAI  # type: ignore

        if not config.OPENAI_API_KEY:
            print(
                "[claim_extractor] OPENAI_API_KEY not set; falling back to spaCy/Python.",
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
            claims = [c.strip() for c in claims if isinstance(c, str) and len(c.strip()) >= 15]
            return claims
        except (json.JSONDecodeError, ValueError) as parse_err:
            print(
                f"[claim_extractor] JSON parse failed ({parse_err}); "
                "falling back to spaCy/Python.",
                file=sys.stderr,
            )
            return _extract_spacy(text)

    except ImportError:
        print(
            "[claim_extractor] openai package not installed; falling back to spaCy/Python.",
            file=sys.stderr,
        )
        return _extract_spacy(text)
    except Exception as api_err:  # noqa: BLE001
        print(
            f"[claim_extractor] OpenAI API error ({api_err}); "
            "falling back to spaCy/Python.",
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

    extractor_used = "spaCy" if _SPACY_AVAILABLE else "pure-Python"
    print(f"[claim_extractor] Found {len(claims)} claim(s) using method='{method}' ({extractor_used}).")
    return claims


# ---------------------------------------------------------------------------
# Quick sanity-check when run as a script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _SAMPLE = """
    Wikipedia is an online encyclopedia that was founded on January 15, 2001,
    by Jimmy Wales and Larry Sanger. It is written collaboratively by volunteers
    around the world and hosted by the Wikimedia Foundation, a nonprofit organization.
    Wikipedia has more than 60 million articles in over 300 languages.
    NASA launched the Gravity Probe B satellite in 2004 to test Einstein's theory.
    DARPA launched a classified antigravity research program in 2019 with a budget
    of 4.3 billion dollars.
    """
    print(f"=== spaCy available: {_SPACY_AVAILABLE} ===")
    print("=== Extraction result ===")
    for i, c in enumerate(extract_claims(_SAMPLE, method="spacy"), 1):
        print(f"  {i}. {c}")

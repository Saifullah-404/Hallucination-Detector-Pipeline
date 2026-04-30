# config.py — Hallucination Detector Configuration  v3.0
# Optimized for speed (<10s) + accuracy

import os
from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# Fast cross-encoder NLI — ~10x faster than DeBERTa-v3 on CPU, still accurate
NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
# Sentence embedding model for semantic similarity
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# LLM for GPT-based claim extraction (optional)
LLM_MODEL = "gpt-4o-mini"

# ---------------------------------------------------------------------------
# Evidence Retrieval (tuned for speed)
# ---------------------------------------------------------------------------
TOP_K_PASSAGES = 5         # Top-5 passages per claim
MIN_PASSAGE_LENGTH = 40
WIKI_MAX_ARTICLES = 3      # Fetch up to 3 articles max per claim for better recall
WIKI_QUERY_VARIANTS = 1    # Single query — fastest path

# ---------------------------------------------------------------------------
# Score Fusion Weights
# ---------------------------------------------------------------------------
NLI_WEIGHT = 0.70
SIM_WEIGHT = 0.30

# Entailment boost: if a single passage entailment prob is above threshold
ENTAILMENT_BOOST = 0.10              # Stronger boost for clear entailment signals
ENTAILMENT_BOOST_THRESHOLD = 0.55   # Lower threshold — Wikipedia entailments are often 0.6+

# ---------------------------------------------------------------------------
# Verdict Thresholds (calibrated for MiniLM NLI on Wikipedia evidence)
# ---------------------------------------------------------------------------
# MiniLM on Wikipedia often scores true facts in 0.50–0.65 range; lowering
# VERIFIED_THRESHOLD ensures genuine Wikipedia facts get VERIFIED verdict.
VERIFIED_THRESHOLD = 0.50
HALLUCINATED_THRESHOLD = 0.26

# ---------------------------------------------------------------------------
# Domain Penalty — only truly pseudoscientific claims
# ---------------------------------------------------------------------------
EXTRAORDINARY_CLAIM_KEYWORDS = [
    "antigravity", "free energy", "faster than light",
    "zero point energy", "perpetual motion",
    "alien technology", "teleportation device",
    "time travel machine"
]
EXTRAORDINARY_PENALTY = 0.08

# ---------------------------------------------------------------------------
# UI Colours
# ---------------------------------------------------------------------------
COLOR_VERIFIED = "#16A34A"
COLOR_UNCERTAIN = "#D97706"
COLOR_HALLUCINATED = "#DC2626"

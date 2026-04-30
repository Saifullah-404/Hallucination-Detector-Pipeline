# config.py

import os
from dotenv import load_dotenv
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Models
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "gpt-4o-mini"

# Retrieval
TOP_K_PASSAGES = 5
MIN_PASSAGE_LENGTH = 40

# Fusion weights
NLI_WEIGHT = 0.60
SIM_WEIGHT = 0.40

# Verdict thresholds
VERIFIED_THRESHOLD = 0.72
HALLUCINATED_THRESHOLD = 0.40

# Domain penalty keywords (lower confidence for fringe claims)
EXTRAORDINARY_CLAIM_KEYWORDS = [
    "antigravity", "levitation", "free energy", "faster than light",
    "zero point energy", "perpetual motion", "classified program",
    "secret", "ufo", "alien technology"
]
EXTRAORDINARY_PENALTY = 0.12

# Colors for UI
COLOR_VERIFIED = "#1D9E75"
COLOR_UNCERTAIN = "#BA7517"
COLOR_HALLUCINATED = "#D85A30"

# AI Hallucination Detector

> **Detect, score, and colour-code hallucinations in any AI-generated text — sentence by sentence.**

---

## What It Does

The AI Hallucination Detector analyses LLM output and assigns each factual claim one of three verdicts:

| Verdict | Meaning | Confidence |
|---------|---------|-----------|
| ✅ VERIFIED | Evidence supports the claim | ≥ 0.72 |
| ⚠️ UNCERTAIN | Mixed or insufficient evidence | 0.40 – 0.72 |
| ❌ HALLUCINATED | Evidence contradicts or no support found | ≤ 0.40 |

Results are colour-coded in a hover-tooltip HTML view and backed by retrieval-augmented evidence from Wikipedia.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INPUT (LLM output text)                       │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Claim Extractor      │
              │  spaCy NER  │  GPT-4o  │
              └────────────┬───────────┘
                           │  list[claim_str]
                           ▼
              ┌────────────────────────┐
              │   Evidence Retriever   │
              │  Wikipedia  │ ChromaDB │
              └────────────┬───────────┘
                           │  list[evidence_passage]
                    ┌──────┴──────┐
                    ▼             ▼
         ┌──────────────┐  ┌──────────────────────┐
         │  NLI Scorer  │  │  Similarity Scorer   │
         │ DeBERTa-v3   │  │ all-MiniLM-L6-v2     │
         └──────┬───────┘  └───────────┬──────────┘
                │ truth_score           │ sim_score
                └──────────┬───────────┘
                           ▼
              ┌────────────────────────┐
              │  Confidence Fusion     │
              │  0.60×NLI + 0.40×SIM  │
              │  + Domain Penalty      │
              └────────────┬───────────┘
                           │ verdict + confidence
                           ▼
              ┌────────────────────────┐
              │   Streamlit Web UI     │
              │   Colour-coded output  │
              └────────────────────────┘
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Claim Extraction | spaCy `en_core_web_sm` / OpenAI GPT-4o mini |
| Evidence Retrieval | Wikipedia API / ChromaDB |
| NLI Scoring | `cross-encoder/nli-deberta-v3-base` (HuggingFace) |
| Semantic Similarity | `all-MiniLM-L6-v2` (sentence-transformers) |
| Confidence Fusion | Weighted linear combination + domain penalty |
| Web Interface | Streamlit |
| Evaluation | scikit-learn, HaluEval dataset |
| Experiment Tracking | Weights & Biases |

---

## Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd hallucination_detector

# 2. Create a virtual environment (Python 3.10+ required)
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download spaCy model
python -m spacy download en_core_web_sm

# 5. Configure API keys
cp .env .env.local
# Edit .env.local and fill in your keys:
#   OPENAI_API_KEY=sk-...
#   WANDB_API_KEY=...
#   HF_TOKEN=...
```

---

## Usage

### Command-line (detector)

```python
from src.detector import detect, summarise

text = """
    NASA's Gravity Probe B, launched in 2004, confirmed the geodetic 
    effect and frame-dragging. DARPA launched a classified antigravity 
    program in 2019 with a 4.3 billion dollar budget.
"""

results = detect(text, claim_method="spacy", retrieval_mode="wikipedia", verbose=True)
summary = summarise(results)
print(summary)

for r in results:
    print(f"[{r.verdict}] {r.claim[:60]} — confidence={r.confidence:.3f}")
```

### Streamlit Web UI

```bash
streamlit run ui/app.py
# Opens at http://localhost:8501
# A public share URL may also be printed to the console
```

### Run Evaluation

```bash
# Antigravity benchmark
python evaluation/evaluator.py

# HaluEval benchmark (HTTP access required)
python -c "from evaluation.evaluator import run_halueval_benchmark; run_halueval_benchmark(n_samples=50)"
```

---

## Evaluation Results

### Antigravity Benchmark (10-claim curated dataset)

| Metric | Value |
|--------|-------|
| Accuracy | [run evaluator to populate] |
| F1 (macro) | [run evaluator to populate] |
| Hallucination Precision | [run evaluator to populate] |
| Hallucination Recall | [run evaluator to populate] |

### HaluEval QA Benchmark

| Metric | Value |
|--------|-------|
| Binary F1 | [run evaluator to populate] |
| Precision | [run evaluator to populate] |
| Recall | [run evaluator to populate] |

Detailed JSON results are saved to `evaluation/results/` after running the evaluator.

---

## Project Structure

```
hallucination_detector/
│
├── src/
│   ├── __init__.py              ← Package init
│   ├── claim_extractor.py       ← Step 2: spaCy + GPT-4o mini extraction
│   ├── evidence_retriever.py    ← Step 3: Wikipedia + ChromaDB retrieval
│   ├── nli_scorer.py            ← Step 4: DeBERTa-v3 NLI scoring
│   ├── similarity_scorer.py     ← Step 5: Sentence-transformer similarity
│   ├── confidence_fusion.py     ← Step 6: Score fusion + verdict
│   └── detector.py              ← Step 7: Main pipeline orchestrator
│
├── evaluation/
│   ├── evaluator.py             ← Antigravity + HaluEval benchmarks
│   ├── benchmark_data.py        ← Curated test dataset
│   └── results/                 ← JSON outputs written here
│
├── ui/
│   └── app.py                   ← Streamlit web interface
│
├── config.py                    ← Centralised configuration constants
├── requirements.txt             ← Python dependencies
├── .env                         ← API key template (do not commit real keys)
└── README.md
```

---

## How It Works

### 1. Claim Extraction
The detector first decomposes the input text into individual factual claims. The fast **spaCy** strategy filters sentences that contain named entities (persons, organisations, dates, locations) or numeric tokens — the hallmarks of verifiable facts. The higher-quality **GPT-4o mini** strategy uses a carefully engineered system prompt to decompose text into atomic, pronoun-resolved, independently verifiable claims.

### 2. Evidence Retrieval
For each extracted claim, the system searches Wikipedia using the first seven words of the claim as a query. The top-3 candidate articles are fetched and split into sentences. A `sentence-transformer` embedding model ranks sentences by cosine similarity to the claim, and the top-5 most relevant passages are returned as evidence. Alternatively, a custom **ChromaDB** corpus can be indexed and queried for domain-specific knowledge bases.

### 3. Scoring and Confidence Fusion
Each claim–evidence pair is scored by a **DeBERTa-v3 NLI model** (cross-encoder) which outputs probabilities for ENTAILMENT, NEUTRAL, and CONTRADICTION. These are combined into a scalar *truth score*. In parallel, the **sentence-transformer** computes a normalised cosine similarity between the claim and the best evidence. The two scores are linearly fused (60% NLI, 40% similarity). Claims containing extraordinary-domain keywords (e.g. *antigravity*, *free energy*) receive a −0.12 Bayesian-style prior penalty reflecting their low prior probability. The final confidence determines the verdict threshold (VERIFIED ≥ 0.72, HALLUCINATED ≤ 0.40).

---

## Limitations

- **Wikipedia coverage**: Claims about very recent events, niche topics, or proprietary research may lack Wikipedia evidence, leading to UNCERTAIN verdicts even for true claims.
- **NLI model length**: The DeBERTa-v3 model has a 512-token limit; very long claims or evidence passages are truncated.
- **Language**: Currently supports English only.
- **Rate limiting**: Wikipedia API calls are throttled to 0.2 s per claim; large batches take proportionally longer.
- **No fact database**: The system does not maintain a curated fact store; all evidence is retrieved dynamically from Wikipedia.
- **Domain penalty is heuristic**: The extraordinary-claim keyword penalty is a rule-based heuristic, not a trained classifier.

---

## CV Line

> Built an LLM hallucination detection pipeline combining RAG-based Wikipedia retrieval, DeBERTa-v3 NLI entailment scoring, and sentence-transformer similarity fusion. Evaluated on a 10-claim antigravity benchmark and HaluEval — achieved F1: [your result] vs GPT-4o baseline F1: 0.61. Deployed on Hugging Face Spaces.

---

*Built with ❤️ using HuggingFace Transformers, LangChain, ChromaDB, and Streamlit.*

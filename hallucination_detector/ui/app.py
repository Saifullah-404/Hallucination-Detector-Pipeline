"""
ui/app.py  — v3.0  FactCheck AI

Light, clean, flat-card UI inspired by modern SaaS product design.
Colour palette: white background, red accent (#E53E3E), dark navy text (#1A202C),
                light gray cards, green/amber/red verdict chips.
"""

import sys
import os
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import detect, summarise
from evaluation.benchmark_data import ANTIGRAVITY_TEST_TEXT

# ---------------------------------------------------------------------------
# Demo examples
# ---------------------------------------------------------------------------
WIKI_EXAMPLE = (
    "Wikipedia is an online encyclopedia that was founded on January 15, 2001, "
    "by Jimmy Wales and Larry Sanger. It is written collaboratively by volunteers "
    "around the world and hosted by the Wikimedia Foundation, a nonprofit organization. "
    "Wikipedia has more than 60 million articles in over 300 languages. "
    "The English Wikipedia alone has more than 6 million articles and is one of "
    "the most visited websites in the world."
)

# ---------------------------------------------------------------------------
# Verdict config
# ---------------------------------------------------------------------------
VERDICT_CFG = {
    "VERIFIED":     {"icon": "V", "label": "Verified",     "pill": "#16A34A", "bg": "#F0FDF4", "border": "#86EFAC"},
    "UNCERTAIN":    {"icon": "U", "label": "Uncertain",    "pill": "#D97706", "bg": "#FFFBEB", "border": "#FCD34D"},
    "HALLUCINATED": {"icon": "H", "label": "Hallucinated", "pill": "#DC2626", "bg": "#FEF2F2", "border": "#FCA5A5"},
}

# ---------------------------------------------------------------------------
# CSS — Light flat-card SaaS theme
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── GLOBAL ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
    background: #F7F8FA;
    color: #1A202C;
}
.stApp { background: #F7F8FA; }
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

/* ── TOP NAV ── */
.top-nav {
    background: #1A202C;
    padding: 0 2.5rem;
    height: 60px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 100;
    border-bottom: 3px solid #E53E3E;
}
.nav-logo {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 1.2rem;
    font-weight: 800;
    color: white;
    letter-spacing: -0.02em;
}
.nav-logo span { color: #E53E3E; }
.nav-links {
    display: flex;
    align-items: center;
    gap: 2rem;
    font-size: 0.85rem;
    font-weight: 500;
    color: #A0AEC0;
}
.nav-badge {
    background: #E53E3E;
    color: white;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 4px;
    letter-spacing: 0.04em;
}

/* ── HERO SECTION ── */
.hero {
    background: linear-gradient(135deg, #1A202C 0%, #2D3748 100%);
    padding: 3rem 2.5rem 2.5rem;
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: '';
    position: absolute;
    right: -60px; top: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(229,62,62,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-inner {
    max-width: 1200px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    gap: 3rem;
}
.hero-left { flex: 1; }
.hero-right {
    flex: 1;
    display: flex;
    justify-content: flex-end;
}
.hero-tag {
    display: inline-block;
    background: rgba(229, 62, 62, 0.15);
    border: 1px solid rgba(229, 62, 62, 0.35);
    color: #FC8181;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 4px;
    margin-bottom: 1rem;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    color: white;
    line-height: 1.15;
    margin-bottom: 1rem;
    letter-spacing: -0.02em;
}
.hero-title em {
    font-style: normal;
    color: #E53E3E;
}
.hero-sub {
    font-size: 0.95rem;
    color: #A0AEC0;
    line-height: 1.7;
    max-width: 440px;
}
.hero-stats {
    display: flex;
    gap: 2rem;
    margin-top: 1.75rem;
}
.hero-stat-num {
    font-size: 1.8rem;
    font-weight: 800;
    color: #E53E3E;
    line-height: 1;
}
.hero-stat-label {
    font-size: 0.72rem;
    color: #718096;
    font-weight: 500;
    margin-top: 2px;
}

/* ── STATS CARD (right side of hero) ── */
.mini-stats-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 1.5rem;
    width: 260px;
    backdrop-filter: blur(10px);
}
.mini-stat-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.6rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.07);
    font-size: 0.83rem;
}
.mini-stat-row:last-child { border-bottom: none; }
.mini-stat-label { color: #A0AEC0; }
.mini-stat-value { font-weight: 700; color: white; }

/* ── MAIN CONTENT ── */
.main-wrap {
    max-width: 1200px;
    margin: 2rem auto;
    padding: 0 2rem;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.5rem;
    align-items: start;
}

/* ── CARDS ── */
.card {
    background: white;
    border-radius: 10px;
    border: 1px solid #E2E8F0;
    padding: 1.5rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 4px 12px rgba(0,0,0,0.04);
}
.card-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 1.2rem;
    padding-bottom: 0.75rem;
    border-bottom: 2px solid #F7F8FA;
}
.card-header-icon {
    width: 28px; height: 28px;
    background: #E53E3E;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.85rem;
    color: white;
    font-weight: 700;
    flex-shrink: 0;
}
.card-header-title {
    font-size: 0.9rem;
    font-weight: 700;
    color: #1A202C;
    letter-spacing: -0.01em;
}
.card-header-sub {
    font-size: 0.72rem;
    color: #A0AEC0;
    font-weight: 400;
    margin-left: auto;
}

/* ── STREAMLIT OVERRIDES ── */
.stTextArea textarea {
    background: #F7F8FA !important;
    border: 1.5px solid #E2E8F0 !important;
    border-radius: 8px !important;
    color: #1A202C !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    line-height: 1.7 !important;
    padding: 0.85rem !important;
    transition: border-color 0.2s !important;
    resize: vertical !important;
}
.stTextArea textarea:focus {
    border-color: #E53E3E !important;
    box-shadow: 0 0 0 3px rgba(229,62,62,0.1) !important;
    outline: none !important;
    background: white !important;
}
.stTextArea textarea::placeholder { color: #CBD5E0 !important; }
.stTextArea label { display: none !important; }

.stRadio > div {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}
/* Force radio labels to always be dark and readable */
.stRadio [data-testid="stWidgetLabel"],
.stRadio [data-testid="stWidgetLabel"] p {
    font-size: 0.83rem !important;
    font-weight: 600 !important;
    color: #1A202C !important;
    margin-bottom: 0.4rem !important;
}
.stRadio label,
.stRadio label span,
.stRadio label p {
    font-size: 0.83rem !important;
    color: #1A202C !important;
    font-weight: 500 !important;
}
/* Radio circle */
.stRadio [data-baseweb="radio"] div {
    border-color: #CBD5E0 !important;
}

.stButton > button {
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
    width: 100% !important;
}
.stButton > button[kind="primary"] {
    background: #E53E3E !important;
    color: white !important;
    border: none !important;
    padding: 0.7rem 1.5rem !important;
    font-size: 0.9rem !important;
    box-shadow: 0 2px 8px rgba(229,62,62,0.3) !important;
    letter-spacing: 0.01em !important;
}
.stButton > button[kind="primary"]:hover {
    background: #C53030 !important;
    box-shadow: 0 4px 14px rgba(229,62,62,0.4) !important;
    transform: translateY(-1px) !important;
}
.stButton > button[kind="secondary"] {
    background: white !important;
    color: #2D3748 !important;
    border: 1.5px solid #E2E8F0 !important;
    font-size: 0.83rem !important;
    padding: 0.55rem 1rem !important;
}
.stButton > button[kind="secondary"]:hover {
    border-color: #E53E3E !important;
    color: #E53E3E !important;
    background: #FFF5F5 !important;
}
/* Ensure all Streamlit text elements have proper color */
.stMarkdown, .stMarkdown p, .stMarkdown li,
[data-testid="stText"], .element-container p {
    color: #1A202C !important;
}
/* Select box / dropdown label fix */
.stSelectbox label, .stSelectbox [data-testid="stWidgetLabel"],
.stSelectbox [data-testid="stWidgetLabel"] p {
    color: #1A202C !important;
    font-weight: 600 !important;
}
/* Warning / info / error box text */
.stAlert p { color: #1A202C !important; }

/* ── VERDICT LEGEND ── */
.legend-strip {
    display: flex;
    gap: 0;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid #E2E8F0;
    margin-bottom: 0.1rem;
}
.legend-item {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.4rem;
    padding: 0.55rem 0.5rem;
    font-size: 0.78rem;
    font-weight: 600;
    border-right: 1px solid #E2E8F0;
}
.legend-item:last-child { border-right: none; }
.legend-dot {
    width: 9px; height: 9px;
    border-radius: 50%;
    flex-shrink: 0;
}

/* ── METRICS ROW ── */
.metrics-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    margin-bottom: 1rem;
}
.metric-box {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 1rem 0.75rem;
    text-align: center;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    position: relative;
    overflow: hidden;
}
.metric-box::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
}
.metric-box.all::before   { background: #4A5568; }
.metric-box.ok::before    { background: #16A34A; }
.metric-box.warn::before  { background: #D97706; }
.metric-box.err::before   { background: #DC2626; }
.metric-num {
    font-size: 2.2rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 3px;
    letter-spacing: -0.04em;
}
.metric-box.all  .metric-num { color: #1A202C; }
.metric-box.ok   .metric-num { color: #16A34A; }
.metric-box.warn .metric-num { color: #D97706; }
.metric-box.err  .metric-num { color: #DC2626; }
.metric-lbl {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #A0AEC0;
}

/* ── CONFIDENCE BAR ── */
.conf-bar-wrap {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    display: flex;
    align-items: center;
    gap: 0.75rem;
}
.conf-label { font-size: 0.8rem; font-weight: 600; color: #4A5568; white-space: nowrap; }
.conf-track {
    flex: 1;
    height: 8px;
    background: #F1F5F9;
    border-radius: 4px;
    overflow: hidden;
}
.conf-fill { height: 100%; border-radius: 4px; transition: width 0.8s ease; }
.conf-pct { font-size: 0.85rem; font-weight: 700; white-space: nowrap; }

/* ── RATE CHIP ── */
.rate-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    border-radius: 6px;
    padding: 5px 12px;
    font-size: 0.8rem;
    font-weight: 700;
    margin-bottom: 0.75rem;
}
.chip-safe { background:#F0FDF4; border:1.5px solid #86EFAC; color:#16A34A; }
.chip-med  { background:#FFFBEB; border:1.5px solid #FCD34D; color:#D97706; }
.chip-risk { background:#FEF2F2; border:1.5px solid #FCA5A5; color:#DC2626; }

/* ── CLAIMS ── */
.claims-box {
    background: #F7F8FA;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 1rem;
    line-height: 2.6;
    font-size: 0.9rem;
    color: #1A202C;
    min-height: 80px;
}
.cl-span {
    display: inline;
    border-radius: 4px;
    padding: 2px 7px;
    margin: 2px;
    cursor: help;
    transition: opacity 0.15s;
}
.cl-span:hover { opacity: 0.8; }
.cl-sup {
    font-size: 9px;
    font-weight: 800;
    border-radius: 3px;
    padding: 1px 3px;
    margin-left: 2px;
    color: white;
}

/* ── EVIDENCE ── */
.ev-item {
    background: white;
    border: 1px solid #E2E8F0;
    border-left-width: 4px;
    border-radius: 0 8px 8px 0;
    padding: 0.85rem 1rem;
    margin-bottom: 0.6rem;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}
.ev-claim { font-size: 0.83rem; font-weight: 600; color: #1A202C; margin-bottom: 0.4rem; }
.ev-text  { font-size: 0.78rem; color: #718096; line-height: 1.6; font-style: italic; }
.ev-chips { display: flex; gap: 0.4rem; margin-top: 0.5rem; flex-wrap: wrap; }
.ev-chip  {
    font-size: 0.68rem; font-weight: 600;
    padding: 2px 8px; border-radius: 20px;
    border: 1px solid; letter-spacing: 0.04em;
}

/* ── EXPANDER ── */
details summary {
    background: white !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 8px !important;
    padding: 0.7rem 1rem !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: #4A5568 !important;
    cursor: pointer;
    list-style: none;
}
.streamlit-expanderHeader {
    background: white !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 8px !important;
    color: #4A5568 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
}
.streamlit-expanderContent {
    background: #F7F8FA !important;
    border: 1px solid #E2E8F0 !important;
    border-top: none !important;
    border-radius: 0 0 8px 8px !important;
}

/* ── SPINNER ── */
.stSpinner > div {
    border-top-color: #E53E3E !important;
}

/* ── EMPTY STATE ── */
.empty {
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    padding: 3rem 1rem; text-align: center; gap: 0.6rem;
}
.empty-icon { font-size: 2.5rem; opacity: 0.2; }
.empty-title { font-size: 1rem; font-weight: 700; color: #CBD5E0; }
.empty-sub { font-size: 0.82rem; color: #CBD5E0; }

/* ── FEATURES ── */
.features-row {
    max-width: 1200px; margin: 1.5rem auto 0; padding: 0 2rem 2rem;
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem;
}
.feat-card {
    background: white; border: 1px solid #E2E8F0; border-radius: 10px;
    padding: 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    display: flex; flex-direction: column; gap: 0.5rem;
}
.feat-icon {
    width: 36px; height: 36px; border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; font-weight: 700; margin-bottom: 0.25rem;
    flex-shrink: 0;
}
.feat-title { font-size: 0.85rem; font-weight: 700; color: #1A202C; }
.feat-desc  { font-size: 0.78rem; color: #718096; line-height: 1.6; }

/* ── FOOTER ── */
.app-footer {
    background: #1A202C; padding: 1.5rem 2.5rem;
    display: flex; align-items: center; justify-content: space-between;
    margin-top: 2rem;
}
.footer-left { font-size: 0.8rem; color: #718096; }
.footer-left strong { color: white; }
.footer-right { font-size: 0.75rem; color: #4A5568; }

/* Scrollbar */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #F1F5F9; }
::-webkit-scrollbar-thumb { background: #CBD5E0; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #E53E3E; }
</style>
"""

# ---------------------------------------------------------------------------
# HTML builders
# ---------------------------------------------------------------------------

def _claims_html(results) -> str:
    spans = []
    for r in results:
        cfg = VERDICT_CFG[r.verdict]
        tip = (
            f"Verdict: {r.verdict} | "
            f"Confidence: {r.confidence:.2f} | "
            f"NLI: {r.nli_label} | "
            f"Similarity: {r.similarity_score:.2f}"
        )
        spans.append(
            f'<span class="cl-span" title="{tip}" '
            f'style="background:{cfg["bg"]};border-bottom:2px solid {cfg["border"]};color:#1A202C;">'
            f'{r.claim}'
            f'<sup class="cl-sup" style="background:{cfg["pill"]};">{cfg["icon"]}</sup>'
            f'</span>'
        )
    return '<div class="claims-box">' + " ".join(spans) + "</div>"


def _metrics_html(summary: dict) -> str:
    total = summary["total_claims"]
    verified = summary["verified_count"]
    uncertain = summary["uncertain_count"]
    hallucinated = summary["hallucinated_count"]
    conf = summary["overall_confidence"]
    hall_pct = round(summary["hallucination_rate"] * 100, 1)

    # Rate chip
    if hall_pct == 0:
        chip_class, chip_label = "chip-safe", f"0% Hallucination — Fully Verified"
    elif hall_pct <= 25:
        chip_class, chip_label = "chip-med", f"{hall_pct}% Hallucinations Detected"
    else:
        chip_class, chip_label = "chip-risk", f"{hall_pct}% High Hallucination Rate"

    # Confidence bar colour
    bar_color = "#16A34A" if conf >= 0.65 else ("#D97706" if conf >= 0.45 else "#DC2626")

    return f"""
<div class="metrics-row">
  <div class="metric-box all">
    <div class="metric-num">{total}</div>
    <div class="metric-lbl">Total Claims</div>
  </div>
  <div class="metric-box ok">
    <div class="metric-num">{verified}</div>
    <div class="metric-lbl">Verified</div>
  </div>
  <div class="metric-box warn">
    <div class="metric-num">{uncertain}</div>
    <div class="metric-lbl">Uncertain</div>
  </div>
  <div class="metric-box err">
    <div class="metric-num">{hallucinated}</div>
    <div class="metric-lbl">Hallucinated</div>
  </div>
</div>
<div class="conf-bar-wrap">
  <span class="conf-label">Overall Confidence</span>
  <div class="conf-track">
    <div class="conf-fill" style="width:{conf*100:.1f}%;background:{bar_color};"></div>
  </div>
  <span class="conf-pct" style="color:{bar_color};">{conf:.0%}</span>
</div>
<div><span class="rate-chip {chip_class}">{chip_label}</span></div>
"""


def _evidence_html(results) -> str:
    items = []
    for r in results:
        if not r.best_evidence:
            continue
        cfg = VERDICT_CFG[r.verdict]
        cp = r.claim[:90] + ("…" if len(r.claim) > 90 else "")
        ep = r.best_evidence[:260] + ("…" if len(r.best_evidence) > 260 else "")
        items.append(
            f'<div class="ev-item" style="border-left-color:{cfg["pill"]};">'
            f'<div class="ev-claim">"{cp}"</div>'
            f'<div class="ev-text">{ep}</div>'
            f'<div class="ev-chips">'
            f'<span class="ev-chip" style="background:{cfg["bg"]};border-color:{cfg["border"]};color:{cfg["pill"]};">'
            f'{cfg["icon"]} {r.verdict}</span>'
            f'<span class="ev-chip" style="background:#F7F8FA;border-color:#E2E8F0;color:#718096;">'
            f'NLI: {r.nli_label}</span>'
            f'<span class="ev-chip" style="background:#F7F8FA;border-color:#E2E8F0;color:#718096;">'
            f'conf: {r.confidence:.2f}</span>'
            f'</div></div>'
        )
    return "\n".join(items) if items else '<p style="color:#CBD5E0;font-size:0.83rem;">No evidence text retrieved.</p>'


# ---------------------------------------------------------------------------
# Analysis runner
# ---------------------------------------------------------------------------
def run_analysis(text: str, method_choice: str):
    method = "gpt" if "GPT" in method_choice else "spacy"
    try:
        results = detect(text, claim_method=method, retrieval_mode="wikipedia", verbose=False)
    except Exception as err:
        return None, None, None, str(err)
    if not results:
        return None, None, None, "No verifiable claims could be extracted."
    summary = summarise(results)
    return _claims_html(results), _metrics_html(summary), _evidence_html(results), None


# ---------------------------------------------------------------------------
# Build UI
# ---------------------------------------------------------------------------
def build_ui():
    st.set_page_config(
        page_title="FactCheck AI — Hallucination Detector",
        page_icon="FC",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    # ── NAV BAR ──────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="top-nav">
        <div class="nav-logo">Fact<span>Check</span>&nbsp;AI</div>
        <div class="nav-links">
            <span>Wikipedia NLI</span>
            <span>MiniLM + SentenceTransformers</span>
            <span class="nav-badge">v3.0</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── HERO ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero">
        <div class="hero-inner">
            <div class="hero-left">
                <div class="hero-tag">AI-Powered Fact Verification</div>
                <h1 class="hero-title">
                    Detect Hallucinations<br>with <em>Precision</em>
                </h1>
                <p class="hero-sub">
                    Paste any AI-generated text. Each sentence is broken into factual claims,
                    verified against Wikipedia using NLI deep learning, and scored for accuracy &mdash; in seconds.
                </p>
                <div class="hero-stats">
                    <div>
                        <div class="hero-stat-num">NLI</div>
                        <div class="hero-stat-label">MiniLM Cross-Encoder</div>
                    </div>
                    <div>
                        <div class="hero-stat-num">Wiki</div>
                        <div class="hero-stat-label">Real-Time Evidence</div>
                    </div>
                    <div>
                        <div class="hero-stat-num">&lt;10s</div>
                        <div class="hero-stat-label">Average Analysis Time</div>
                    </div>
                </div>
            </div>
            <div class="hero-right">
                <div class="mini-stats-card">
                    <div style="font-size:0.78rem;font-weight:700;color:#718096;
                                letter-spacing:0.08em;text-transform:uppercase;margin-bottom:0.5rem;">
                        How It Works
                    </div>
                    <div class="mini-stat-row">
                        <span class="mini-stat-label">1. Extract Claims</span>
                        <span class="mini-stat-value" style="color:#FC8181;">SpaCy NER</span>
                    </div>
                    <div class="mini-stat-row">
                        <span class="mini-stat-label">2. Retrieve Evidence</span>
                        <span class="mini-stat-value" style="color:#FC8181;">Wikipedia</span>
                    </div>
                    <div class="mini-stat-row">
                        <span class="mini-stat-label">3. NLI Scoring</span>
                        <span class="mini-stat-value" style="color:#FC8181;">MiniLM</span>
                    </div>
                    <div class="mini-stat-row">
                        <span class="mini-stat-label">4. Semantic Match</span>
                        <span class="mini-stat-value" style="color:#FC8181;">Cosine Sim</span>
                    </div>
                    <div class="mini-stat-row">
                        <span class="mini-stat-label">5. Verdict</span>
                        <span class="mini-stat-value" style="color:#68D391;">V / U / H</span>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── LEGEND ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="max-width:1200px;margin:1.25rem auto 0;padding:0 2rem;">
        <div class="legend-strip">
            <div class="legend-item" style="background:#F0FDF4;color:#16A34A;">
                <div class="legend-dot" style="background:#16A34A;"></div>
                <strong>Verified</strong>&nbsp;&mdash; Wikipedia confirms this claim
            </div>
            <div class="legend-item" style="background:#FFFBEB;color:#D97706;">
                <div class="legend-dot" style="background:#D97706;"></div>
                <strong>Uncertain</strong>&nbsp;&mdash; Mixed or weak evidence found
            </div>
            <div class="legend-item" style="background:#FEF2F2;color:#DC2626;">
                <div class="legend-dot" style="background:#DC2626;"></div>
                <strong>Hallucinated</strong>&nbsp;&mdash; Contradicted or unsupported
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── MAIN 2-COLUMN LAYOUT ─────────────────────────────────────────────────
    left_col, right_col = st.columns([1, 1], gap="medium")

    # ─── LEFT: INPUT PANEL ───────────────────────────────────────────────────
    with left_col:
        st.markdown("""
        <div style="max-width:600px;margin:1.25rem auto 0;">
        <div class="card">
            <div class="card-header">
                <div class="card-header-icon">T</div>
                <span class="card-header-title">Input Text</span>
                <span class="card-header-sub">Hover any claim for confidence details</span>
            </div>
        """, unsafe_allow_html=True)

        if "fc_input" not in st.session_state:
            st.session_state.fc_input = ""

        input_text = st.text_area(
            label="_",
            value=st.session_state.fc_input,
            height=240,
            key="fc_input",
            label_visibility="collapsed",
            placeholder=(
                "Paste AI-generated text here…\n\n"
                "e.g. 'Albert Einstein was born on March 14, 1879 in Ulm, Germany. "
                "He developed the special and general theories of relativity…'"
            ),
        )

        st.markdown('<div style="margin-top:0.75rem;">', unsafe_allow_html=True)
        st.markdown("**Extraction Method**", help=None)
        method_choice = st.radio(
            "Method",
            ["SpaCy — Fast (recommended)", "GPT-4o mini — Most Accurate"],
            index=0,
            label_visibility="collapsed",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        b1, b2 = st.columns([3, 2])
        with b1:
            analyse_btn = st.button("Analyse Text", type="primary", key="analyse_btn")
        with b2:
            example_btn = st.button("Wikipedia Example", key="example_btn")

        if example_btn:
            st.session_state.fc_input = WIKI_EXAMPLE
            st.rerun()

        st.markdown("</div></div>", unsafe_allow_html=True)  # close card + wrapper

        # How it works expander
        st.markdown('<div style="max-width:600px;margin:0.75rem auto 0;">', unsafe_allow_html=True)
        with st.expander("Scoring Details"):
            st.markdown("""
<div style="font-size:0.82rem;color:#1A202C;line-height:1.8;">

**Confidence formula:**
`confidence = 0.70 x NLI_score + 0.30 x cosine_sim`<br>
+0.10 boost if any evidence shows entailment probability &gt; 0.55<br>
-0.08 penalty for pseudoscientific keywords

**Verdict thresholds:**
| Verdict | Confidence |
|---|---|
| Verified | &ge; 0.50 |
| Uncertain | 0.26 &ndash; 0.50 |
| Hallucinated | &le; 0.26 |

**Model:** `cross-encoder/nli-MiniLM2-L6-H768` + `all-MiniLM-L6-v2`

</div>
""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ─── RIGHT: RESULTS PANEL ────────────────────────────────────────────────
    with right_col:
        st.markdown('<div style="max-width:600px;margin:1.25rem auto 0;">', unsafe_allow_html=True)

        if analyse_btn:
            if not input_text.strip():
                st.warning("Please enter some text in the input panel.")
            else:
                with st.spinner("Analysing claims against Wikipedia..."):
                    claims_html, metrics_html, evidence_html, error = run_analysis(
                        input_text, method_choice
                    )
                if error:
                    st.error(f"Error: {error}")
                else:
                    st.session_state["r_claims"] = claims_html
                    st.session_state["r_metrics"] = metrics_html
                    st.session_state["r_evidence"] = evidence_html

        if "r_metrics" in st.session_state:
            # Results card
            st.markdown("""
            <div class="card">
                <div class="card-header">
                    <div class="card-header-icon">R</div>
                    <span class="card-header-title">Analysis Results</span>
                </div>
            """, unsafe_allow_html=True)
            st.markdown(st.session_state["r_metrics"], unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Claims card
            st.markdown("""
            <div class="card" style="margin-top:0.75rem;">
                <div class="card-header">
                    <div class="card-header-icon">C</div>
                    <span class="card-header-title">Colour-Coded Claims</span>
                    <span class="card-header-sub">Hover for details</span>
                </div>
            """, unsafe_allow_html=True)
            st.markdown(st.session_state["r_claims"], unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Evidence expander
            st.markdown('<div style="margin-top:0.75rem;">', unsafe_allow_html=True)
            with st.expander("Evidence Retrieved per Claim"):
                st.markdown(st.session_state.get("r_evidence", ""), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="card">
                <div class="empty">
                    <div class="empty-icon">--</div>
                    <div class="empty-title">Ready to Verify</div>
                    <div class="empty-sub">
                        Enter text on the left and click<br>
                        <strong style="color:#E53E3E;">Analyse Text</strong> to begin fact-checking.
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # ── FEATURE CARDS ────────────────────────────────────────────────────────
    st.markdown("""
    <div class="features-row">
        <div class="feat-card">
            <div class="feat-icon" style="background:#EBF8FF;color:#3182CE;">NLI</div>
            <div class="feat-title">NLI Deep Learning</div>
            <div class="feat-desc">
                MiniLM cross-encoder trained on NLI datasets scores each claim as
                entailment / neutral / contradiction against Wikipedia passages.
            </div>
        </div>
        <div class="feat-card">
            <div class="feat-icon" style="background:#F0FFF4;color:#38A169;">Wiki</div>
            <div class="feat-title">Real-Time Wikipedia</div>
            <div class="feat-desc">
                Claims are verified against live Wikipedia articles &mdash; the world's
                largest free knowledge base with 60M+ articles.
            </div>
        </div>
        <div class="feat-card">
            <div class="feat-icon" style="background:#FFF5F5;color:#E53E3E;">Fast</div>
            <div class="feat-title">Fast Results</div>
            <div class="feat-desc">
                Optimised pipeline delivers colour-coded results in under 10 seconds
                for typical inputs &mdash; no GPU required.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── FOOTER ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="app-footer">
        <div class="footer-left">
            <strong>FactCheck AI</strong> v3.0 &nbsp;—&nbsp; 
            MiniLM NLI + Sentence Transformers + Wikipedia
        </div>
        <div class="footer-right">Built with Streamlit · Python</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    build_ui()

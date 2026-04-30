"""
ui/app.py

Gradio web interface for the AI Hallucination Detector.

Each sentence of LLM output is colour-coded by verdict:
  - Green  (#dcf5ea border #1D9E75) → VERIFIED
  - Amber  (#fef3dc border #BA7517) → UNCERTAIN
  - Red    (#fde8e0 border #D85A30) → HALLUCINATED

Hover tooltips show the raw confidence, NLI label, and similarity score.
"""

import sys
import os

# Allow running both from the ui/ directory and from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr  # type: ignore

from src.detector import detect, summarise
from evaluation.benchmark_data import ANTIGRAVITY_TEST_TEXT

# ---------------------------------------------------------------------------
# UI colour constants
# ---------------------------------------------------------------------------

_BG_COLORS = {
    "VERIFIED": "#dcf5ea",
    "UNCERTAIN": "#fef3dc",
    "HALLUCINATED": "#fde8e0",
}

_BORDER_COLORS = {
    "VERIFIED": "#1D9E75",
    "UNCERTAIN": "#BA7517",
    "HALLUCINATED": "#D85A30",
}

_SUPERSCRIPT = {
    "VERIFIED": "V",
    "UNCERTAIN": "U",
    "HALLUCINATED": "H",
}

# ---------------------------------------------------------------------------
# Processing function
# ---------------------------------------------------------------------------

def analyse(text: str, method_choice: str):
    """Run hallucination detection on *text* and return Gradio outputs.

    Parameters
    ----------
    text          : User-pasted LLM output.
    method_choice : Radio choice string from the UI.

    Returns
    -------
    tuple[str, str, str]
        (html_output, summary_markdown, evidence_text)
    """
    if not text or not text.strip():
        return "", "", ""

    # Map UI label to internal method key
    method = "gpt" if "GPT" in method_choice else "spacy"

    try:
        results = detect(
            text,
            claim_method=method,
            retrieval_mode="wikipedia",
            verbose=False,
        )
    except Exception as err:  # noqa: BLE001
        error_html = (
            f'<div style="color:#D85A30;padding:1rem;">'
            f"<strong>Detection error:</strong> {err}</div>"
        )
        return error_html, "", ""

    if not results:
        no_claims_html = (
            '<div style="color:#888;padding:1rem;">'
            "No verifiable claims could be extracted from the provided text.</div>"
        )
        return no_claims_html, "", ""

    summary = summarise(results)

    # ------------------------------------------------------------------ HTML
    spans = []
    for r in results:
        bg = _BG_COLORS[r.verdict]
        border = _BORDER_COLORS[r.verdict]
        sup_char = _SUPERSCRIPT[r.verdict]
        tooltip = (
            f"Confidence: {r.confidence:.2f} | "
            f"NLI: {r.nli_label} | "
            f"Similarity: {r.similarity_score:.2f}"
        )
        span = (
            f'<span title="{tooltip}" '
            f'style="background:{bg};border-bottom:3px solid {border};'
            f"padding:2px 5px;margin:2px;border-radius:3px;"
            f'cursor:help;font-size:15px;line-height:2.2;">'
            f"{r.claim}"
            f'<sup style="font-size:10px;color:{border};font-weight:bold;">'
            f"{sup_char}</sup></span>"
        )
        spans.append(span)

    html_output = (
        '<div style="padding:1rem;font-family:\'Segoe UI\',sans-serif;line-height:2.4;">'
        + " ".join(spans)
        + "</div>"
    )

    # ---------------------------------------------------------- Summary table
    hall_pct = round(summary["hallucination_rate"] * 100, 1)
    summary_md = f"""### 📊 Analysis Summary
| Metric | Value |
|--------|-------|
| Claims Analysed | {summary['total_claims']} |
| ✅ Verified | {summary['verified_count']} |
| ⚠️ Uncertain | {summary['uncertain_count']} |
| ❌ Hallucinated | {summary['hallucinated_count']} |
| Overall Confidence | {summary['overall_confidence']:.2f} |
| Hallucination Rate | {hall_pct}% |
"""

    # --------------------------------------------------------- Evidence text
    evidence_lines = []
    for r in results:
        if r.best_evidence:
            claim_preview = r.claim[:70] + ("…" if len(r.claim) > 70 else "")
            evid_preview = r.best_evidence[:200] + ("…" if len(r.best_evidence) > 200 else "")
            evidence_lines.append(
                f"[{r.verdict}] Claim: \"{claim_preview}\"\n"
                f"Evidence: \"{evid_preview}\"\n"
                f"Confidence: {r.confidence:.2f} | NLI: {r.nli_label}\n"
                "---"
            )
    evidence_text = "\n\n".join(evidence_lines) if evidence_lines else "No evidence retrieved."

    return html_output, summary_md, evidence_text


# ---------------------------------------------------------------------------
# Gradio UI definition
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    """Construct and return the Gradio Blocks interface."""

    with gr.Blocks(title="AI Hallucination Detector") as demo:

        gr.Markdown(
            "## 🔍 AI Hallucination Detector\n"
            "Paste any AI-generated text. Each sentence will be verified "
            "against Wikipedia evidence and scored for hallucination risk."
        )

        with gr.Row():
            # ---- LEFT column ----
            with gr.Column(scale=2):
                input_text = gr.Textbox(
                    label="Paste LLM Output Here",
                    lines=10,
                    placeholder="Paste any AI-generated text to verify…",
                )
                method_radio = gr.Radio(
                    choices=["SpaCy (Fast)", "GPT-4o mini (Accurate)"],
                    value="SpaCy (Fast)",
                    label="Claim Extraction Method",
                )
                analyse_btn = gr.Button("🔍 Analyse Text", variant="primary")

            # ---- RIGHT column ----
            with gr.Column(scale=3):
                html_output = gr.HTML(label="Colour-Coded Analysis")
                summary_md = gr.Markdown(label="Summary")

        with gr.Accordion("📋 Evidence Retrieved", open=False):
            evidence_box = gr.Textbox(
                lines=8,
                label="Evidence for each claim",
                interactive=False,
            )

        with gr.Accordion("💡 How to Read This", open=False):
            gr.Markdown(
                """
### Colour coding
| Symbol | Colour | Meaning |
|--------|--------|---------|
| **V** | 🟢 Green | **VERIFIED** — evidence supports the claim (confidence ≥ 0.72) |
| **U** | 🟡 Amber | **UNCERTAIN** — insufficient or mixed evidence (0.40 < confidence < 0.72) |
| **H** | 🔴 Red   | **HALLUCINATED** — evidence contradicts or no support found (confidence ≤ 0.40) |

### Confidence score
The confidence score fuses two signals with a weighted average:
- **NLI truth score** (60 %) — from DeBERTa-v3 entailment probability
- **Semantic similarity** (40 %) — from sentence-transformer cosine similarity

### Domain penalty
Claims containing extraordinary-domain keywords (*antigravity*, *free energy*, 
*faster than light*, etc.) receive an automatic −0.12 confidence penalty 
to account for the high prior probability of such claims being false.

### Hover tooltips
Hover over any highlighted span to see the raw confidence, NLI label, 
and similarity score for that specific claim.
                """
            )

        # ---- Wire up button ----
        analyse_btn.click(
            fn=analyse,
            inputs=[input_text, method_radio],
            outputs=[html_output, summary_md, evidence_box],
        )

        # ---- Pre-loaded example ----
        gr.Examples(
            examples=[[ANTIGRAVITY_TEST_TEXT.strip(), "SpaCy (Fast)"]],
            inputs=[input_text, method_radio],
            label="Example: Antigravity Research Paragraph",
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    demo = build_ui()
    demo.launch(share=True)

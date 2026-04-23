"""
evaluation/evaluator.py

Evaluation pipelines for the AI Hallucination Detector.

  run_antigravity_benchmark() — evaluate on the curated antigravity dataset
  run_halueval_benchmark()    — evaluate on the HaluEval QA benchmark
"""

import json
import os
import sys
from datetime import datetime, timezone
from typing import Dict, List, Tuple

# Ensure project root is on the path when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import detect, summarise
from evaluation.benchmark_data import ANTIGRAVITY_TEST_TEXT, GROUND_TRUTH_LABELS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VERDICT_INT = {"VERIFIED": 0, "UNCERTAIN": 1, "HALLUCINATED": 2}
_INT_VERDICT = {0: "VERIFIED", 1: "UNCERTAIN", 2: "HALLUCINATED"}


def _match_to_ground_truth(claim: str, ground_truths: List[Dict]) -> Dict | None:
    """Return the first ground-truth entry whose keywords appear in *claim*."""
    claim_lower = claim.lower()
    for gt in ground_truths:
        for kw in gt["claim_keywords"]:
            if kw.lower() in claim_lower:
                return gt
    return None


def _ensure_results_dir() -> str:
    """Create and return the evaluation/results directory path."""
    results_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results"
    )
    os.makedirs(results_dir, exist_ok=True)
    return results_dir


# ---------------------------------------------------------------------------
# Antigravity benchmark
# ---------------------------------------------------------------------------

def run_antigravity_benchmark() -> Dict:
    """Evaluate the detector against the curated antigravity benchmark.

    Steps:
      1. Run the detection pipeline on ANTIGRAVITY_TEST_TEXT.
      2. Match each detected claim to a ground-truth entry.
      3. Compute classification metrics.
      4. Save detailed JSON results to evaluation/results/.
      5. Print a clean summary table.

    Returns
    -------
    dict
        Contains accuracy, f1_macro, hallucination precision/recall,
        and per-claim details.
    """
    from sklearn.metrics import (  # type: ignore
        classification_report,
        f1_score,
        accuracy_score,
        precision_recall_fscore_support,
    )

    print("=" * 65)
    print("  Antigravity Benchmark Evaluation")
    print("=" * 65)
    print(f"  Running detector on {len(ANTIGRAVITY_TEST_TEXT.split())} word test paragraph …\n")

    results = detect(
        ANTIGRAVITY_TEST_TEXT,
        claim_method="spacy",
        retrieval_mode="wikipedia",
        verbose=True,
    )

    print(f"\nDetected {len(results)} claims. Matching to ground truth …\n")

    y_true: List[int] = []
    y_pred: List[int] = []
    per_claim: List[Dict] = []
    matched_count = 0

    for r in results:
        gt = _match_to_ground_truth(r.claim, GROUND_TRUTH_LABELS)
        if gt is None:
            continue  # Skip claims that don't match any GT entry

        matched_count += 1
        expected = gt["expected_verdict"]
        predicted = r.verdict

        y_true.append(_VERDICT_INT[expected])
        y_pred.append(_VERDICT_INT[predicted])

        per_claim.append(
            {
                "claim": r.claim,
                "predicted_verdict": predicted,
                "expected_verdict": expected,
                "confidence": r.confidence,
                "correct": predicted == expected,
                "best_evidence_snippet": r.best_evidence[:120] if r.best_evidence else "",
                "note": gt.get("note", ""),
            }
        )

    if not y_true:
        print("[evaluator] No claims matched ground truth entries.", file=sys.stderr)
        return {}

    # ---- Metrics ----
    accuracy = round(accuracy_score(y_true, y_pred), 4)
    f1_macro = round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4)  # type: ignore

    # Hallucination class index = 2
    prec_arr, rec_arr, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[2], zero_division=0
    )
    hall_precision = round(float(prec_arr[0]), 4) if len(prec_arr) else 0.0
    hall_recall = round(float(rec_arr[0]), 4) if len(rec_arr) else 0.0

    print("\n" + "=" * 65)
    print("  Classification Report")
    print("=" * 65)
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=["VERIFIED", "UNCERTAIN", "HALLUCINATED"],
            zero_division=0,
        )
    )

    print(f"  Overall Accuracy          : {accuracy:.4f}")
    print(f"  F1 (macro)                : {f1_macro:.4f}")
    print(f"  Hallucination Precision   : {hall_precision:.4f}")
    print(f"  Hallucination Recall      : {hall_recall:.4f}")

    # ---- Per-claim table ----
    print("\n" + "-" * 65)
    print(f"  {'CLAIM':<42} {'PRED':<13} {'EXP':<13} {'OK'}")
    print("-" * 65)
    for item in per_claim:
        claim_short = item["claim"][:40] + ("…" if len(item["claim"]) > 40 else "")
        ok_mark = "✓" if item["correct"] else "✗"
        print(
            f"  {claim_short:<42} {item['predicted_verdict']:<13} "
            f"{item['expected_verdict']:<13} {ok_mark}"
        )
    print("-" * 65)

    # ---- Persist results ----
    results_dir = _ensure_results_dir()
    output_path = os.path.join(results_dir, "antigravity_benchmark.json")
    output_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_claims_detected": len(results),
        "matched_to_ground_truth": matched_count,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "hallucination_precision": hall_precision,
        "hallucination_recall": hall_recall,
        "per_claim_results": per_claim,
    }
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"\n  Results saved to: {output_path}")
    except OSError as file_err:
        print(f"[evaluator] Could not save results: {file_err}", file=sys.stderr)

    return output_data


# ---------------------------------------------------------------------------
# HaluEval benchmark
# ---------------------------------------------------------------------------

def run_halueval_benchmark(n_samples: int = 100) -> Dict:
    """Evaluate on the HaluEval QA benchmark (binary hallucination detection).

    Parameters
    ----------
    n_samples : Number of dataset samples to evaluate (default 100).

    Returns
    -------
    dict
        Contains binary F1, precision, recall.
    """
    from sklearn.metrics import f1_score, precision_recall_fscore_support  # type: ignore

    print("\n" + "=" * 65)
    print("  HaluEval Benchmark Evaluation")
    print("=" * 65)

    try:
        from datasets import load_dataset  # type: ignore

        dataset = load_dataset("pminervini/HaluEval", "qa_samples", split="data")
    except Exception as err:  # noqa: BLE001
        print(f"[evaluator] Could not load HaluEval dataset: {err}", file=sys.stderr)
        return {}

    samples = list(dataset)[:n_samples]
    print(f"  Evaluating on {len(samples)} samples …\n")

    y_true: List[int] = []
    y_pred: List[int] = []

    for i, sample in enumerate(samples, 1):
        print(f"  Sample {i}/{len(samples)}", end="\r")

        # Hallucinated answer — expect HALLUCINATED (y_true = 1)
        try:
            hall_results = detect(
                str(sample.get("hallucinated_answer", "")),
                claim_method="spacy",
                retrieval_mode="wikipedia",
                verbose=False,
            )
            hall_summary = summarise(hall_results)
            hall_pred = 1 if hall_summary["hallucination_rate"] >= 0.5 else 0
        except Exception as err:  # noqa: BLE001
            print(f"\n[evaluator] Error on hallucinated answer {i}: {err}", file=sys.stderr)
            hall_pred = 0

        y_true.append(1)
        y_pred.append(hall_pred)

        # Right answer — expect NOT hallucinated (y_true = 0)
        try:
            right_results = detect(
                str(sample.get("right_answer", "")),
                claim_method="spacy",
                retrieval_mode="wikipedia",
                verbose=False,
            )
            right_summary = summarise(right_results)
            right_pred = 1 if right_summary["hallucination_rate"] >= 0.5 else 0
        except Exception as err:  # noqa: BLE001
            print(f"\n[evaluator] Error on right answer {i}: {err}", file=sys.stderr)
            right_pred = 1  # Pessimistic fallback

        y_true.append(0)
        y_pred.append(right_pred)

    print()  # New line after progress indicator

    if not y_true:
        print("[evaluator] No HaluEval samples processed.", file=sys.stderr)
        return {}

    f1 = round(f1_score(y_true, y_pred, average="binary", zero_division=0), 4)
    prec_arr, rec_arr, _, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    precision = round(float(prec_arr), 4)
    recall = round(float(rec_arr), 4)

    print(f"\n  HaluEval F1: {f1:.2f} | Precision: {precision:.2f} | Recall: {recall:.2f}")

    # Save results
    results_dir = _ensure_results_dir()
    output_path = os.path.join(results_dir, "halueval_results.json")
    output_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_samples": n_samples,
        "f1_binary": f1,
        "precision": precision,
        "recall": recall,
    }
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2)
        print(f"  Results saved to: {output_path}")
    except OSError as file_err:
        print(f"[evaluator] Could not save HaluEval results: {file_err}", file=sys.stderr)

    return output_data


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_antigravity_benchmark()

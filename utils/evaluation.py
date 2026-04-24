"""
Evaluation utilities for NER models.
Provides token-level and entity-level metrics using seqeval.
"""
import json
from typing import List, Tuple, Dict
from collections import defaultdict
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def compute_ner_metrics(
    true_tags: List[List[str]], pred_tags: List[List[str]]
) -> Dict:
    """
    Compute entity-level P/R/F1 using seqeval (strict BIO evaluation).
    """
    assert len(true_tags) == len(pred_tags)
    # Filter out any -100 aligned padding
    clean_true, clean_pred = [], []
    for t_seq, p_seq in zip(true_tags, pred_tags):
        ct, cp = [], []
        for t, p in zip(t_seq, p_seq):
            if t != "IGNORE":
                ct.append(t)
                cp.append(p)
        if ct:
            clean_true.append(ct)
            clean_pred.append(cp)

    report = classification_report(clean_true, clean_pred, digits=4)
    metrics = {
        "precision": precision_score(clean_true, clean_pred),
        "recall": recall_score(clean_true, clean_pred),
        "f1": f1_score(clean_true, clean_pred),
        "report": report,
    }
    return metrics


def evaluate_timeline(
    predicted_timeline: List[Tuple[int, str]],
    reference_timeline: List[Tuple[int, str]],
) -> Dict:
    """
    Evaluate timeline quality:
    - Coverage: what fraction of reference years appear in predicted
    - Chronological accuracy: is the predicted timeline sorted?
    - Year precision/recall at the year level
    """
    pred_years = set(y for y, _ in predicted_timeline)
    ref_years = set(y for y, _ in reference_timeline)

    tp = pred_years & ref_years
    precision = len(tp) / len(pred_years) if pred_years else 0
    recall = len(tp) / len(ref_years) if ref_years else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # Check chronological order
    pred_year_list = [y for y, _ in predicted_timeline]
    is_sorted = all(pred_year_list[i] <= pred_year_list[i + 1] for i in range(len(pred_year_list) - 1))

    return {
        "num_predicted_entries": len(predicted_timeline),
        "num_reference_entries": len(reference_timeline),
        "year_precision": round(precision, 4),
        "year_recall": round(recall, 4),
        "year_f1": round(f1, 4),
        "chronologically_sorted": is_sorted,
        "unique_years_predicted": len(pred_years),
        "unique_years_reference": len(ref_years),
    }


def format_evaluation_report(
    distilbert_ner_metrics: Dict,
    bilstm_ner_metrics: Dict,
    spacy_timeline_metrics: Dict,
    distilbert_timeline_metrics: Dict,
    bilstm_timeline_metrics: Dict,
) -> str:
    """Format a comprehensive evaluation report."""
    lines = []
    lines.append("=" * 70)
    lines.append("  NER TIMELINE PROJECT — EVALUATION REPORT")
    lines.append("=" * 70)

    lines.append("\n\n1. TOKEN-LEVEL NER METRICS (DistilBERT)")
    lines.append("-" * 50)
    lines.append(distilbert_ner_metrics.get("report", "N/A"))

    lines.append("\n\n2. TOKEN-LEVEL NER METRICS (BiLSTM-CRF)")
    lines.append("-" * 50)
    lines.append(bilstm_ner_metrics.get("report", "N/A"))

    lines.append("\n\n3. TIMELINE EVALUATION")
    lines.append("-" * 50)
    for name, metrics in [
        ("SpaCy Baseline", spacy_timeline_metrics),
        ("DistilBERT", distilbert_timeline_metrics),
        ("BiLSTM-CRF", bilstm_timeline_metrics),
    ]:
        lines.append(f"\n  {name}:")
        for k, v in metrics.items():
            lines.append(f"    {k}: {v}")

    lines.append("\n" + "=" * 70)
    return "\n".join(lines)

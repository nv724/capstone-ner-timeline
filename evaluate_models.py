"""
Compare all three approaches and generate evaluation report.
"""
import os
from utils.evaluation import evaluate_timeline, format_evaluation_report
from utils.timeline import build_spacy_timeline
from config import OUTPUT_DIR, TEST_TXT


def load_timeline(path):
    """Load timeline from output text file."""
    timeline = []
    if not os.path.exists(path):
        return timeline
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if ":" in line:
                parts = line.split(":", 1)
                try:
                    year = int(parts[0].strip())
                    sentence = parts[1].strip()
                    timeline.append((year, sentence))
                except ValueError:
                    continue
    return timeline


def main():
    print("=" * 60)
    print("  Evaluating Models")
    print("=" * 60)

    # Load timelines
    spacy_tl = load_timeline(os.path.join(OUTPUT_DIR, "timeline_spacy.txt"))
    distilbert_tl = load_timeline(os.path.join(OUTPUT_DIR, "timeline_distilbert.txt"))
    bilstm_tl = load_timeline(os.path.join(OUTPUT_DIR, "timeline_bilstm.txt"))

    # Use SpaCy as reference for timeline evaluation
    # (since it's a strong pretrained baseline)
    reference = spacy_tl

    spacy_metrics = evaluate_timeline(spacy_tl, reference)
    distilbert_metrics = evaluate_timeline(distilbert_tl, reference) if distilbert_tl else {"note": "model not trained"}
    bilstm_metrics = evaluate_timeline(bilstm_tl, reference) if bilstm_tl else {"note": "model not trained"}

    # NER metrics (loaded from training if available)
    distilbert_ner = {"report": "(Run train_distilbert.py to generate NER metrics)"}
    bilstm_ner = {"report": "(Run train_bilstm.py to generate NER metrics)"}

    report = format_evaluation_report(
        distilbert_ner, bilstm_ner,
        spacy_metrics, distilbert_metrics, bilstm_metrics,
    )

    print(report)
    report_path = os.path.join(OUTPUT_DIR, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()

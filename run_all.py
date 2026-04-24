"""
Run the complete NER Timeline pipeline end-to-end.

Usage:
    python run_all.py              # Full pipeline (requires GPU for training)
    python run_all.py --skip-train # Skip training, just generate timelines
    python run_all.py --spacy-only # Only SpaCy baseline (no GPU needed)
"""
import os
import sys
import argparse
import time

def main():
    parser = argparse.ArgumentParser(description="NER Timeline — Full Pipeline")
    parser.add_argument("--skip-train", action="store_true", help="Skip model training")
    parser.add_argument("--spacy-only", action="store_true", help="Only run SpaCy baseline")
    args = parser.parse_args()

    start = time.time()
    print("=" * 70)
    print("  NER TIMELINE PROJECT — FULL PIPELINE")
    print("=" * 70)

    # ── Step 1: Preprocessing ────────────────────────────────────────────
    from config import TRAIN_TXT, TRAIN_CSV, TEST_TXT, TEST_CSV, DATA_DIR

    if not os.path.exists(TRAIN_CSV) and os.path.exists(TRAIN_TXT):
        print("\n▶ Step 1: Preprocessing training data...")
        from utils.preprocessing import raw_text_to_bio_csv
        raw_text_to_bio_csv(TRAIN_TXT, TRAIN_CSV)
    else:
        print("\n▶ Step 1: Training CSV already exists or source text missing, skipping.")

    if not os.path.exists(TEST_TXT):
        print(f"  ⚠ Test text not found at {TEST_TXT}")
        print(f"    Place your test text file there and re-run.")
        # Check if uploaded data exists
        uploaded = "/mnt/user-data/uploads/5chapter_set_21-25_.txt"
        if os.path.exists(uploaded):
            import shutil
            shutil.copy(uploaded, TEST_TXT)
            print(f"    → Copied from uploads.")

    # ── Step 2: Training ─────────────────────────────────────────────────
    if not args.skip_train and not args.spacy_only:
        if os.path.exists(TRAIN_CSV):
            print("\n▶ Step 2a: Training DistilBERT...")
            try:
                from train_distilbert import train as train_distilbert
                train_distilbert()
            except Exception as e:
                print(f"  ⚠ DistilBERT training failed: {e}")

            print("\n▶ Step 2b: Training BiLSTM-CRF...")
            try:
                from train_bilstm import train as train_bilstm
                train_bilstm()
            except Exception as e:
                print(f"  ⚠ BiLSTM-CRF training failed: {e}")
        else:
            print("\n▶ Step 2: No training CSV found, skipping training.")
    else:
        print("\n▶ Step 2: Skipping training.")

    # ── Step 3: Generate Timelines ───────────────────────────────────────
    print("\n▶ Step 3: Generating timelines...")
    from generate_timeline import generate_spacy_timeline, run_distilbert_inference, run_bilstm_inference

    generate_spacy_timeline()
    if not args.spacy_only:
        run_distilbert_inference()
        run_bilstm_inference()

    # ── Step 4: Evaluate ─────────────────────────────────────────────────
    print("\n▶ Step 4: Evaluating models...")
    from evaluate_models import main as evaluate
    evaluate()

    elapsed = time.time() - start
    print(f"\n{'=' * 70}")
    print(f"  Pipeline complete in {elapsed/60:.1f} minutes.")
    print(f"  Results in: outputs/")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()

# Performing Named Entity Recognition on Historical Text to Build Historical Timelines

**Author:** Nitin Vadnala  
**Advisor:** Prof. Pei Wang  
**Course:** CIS 9991 Capstone Project

---

## Project Overview

This project develops an NLP system that performs Named Entity Recognition (NER) on historical text to automatically construct chronological timelines. Two machine learning approaches are implemented and compared:

1. **DistilBERT Transformer** — Fine-tuned for token-level NER classification with a linear CRF-style head
2. **BiLSTM-CRF** — Bidirectional LSTM with character-level embeddings and a Conditional Random Field output layer

Both models are trained on a dataset of news articles labeled via SpaCy, and tested on chapters from the U.S. History (OpenStax) textbook. The system extracts DATE entities, associates them with their contextual sentences, and produces a chronologically ordered timeline.

---

## Project Structure

```
capstone/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── config.py                  # Hyperparameters and configuration
├── data/
│   ├── TrainingDataset.txt    # Raw training text (news articles)
│   ├── TrainingDataset.csv    # NER-tagged training data
│   ├── 5chapter_set.txt       # Raw testing text (OpenStax history)
│   └── 5chapter_set.csv       # Formatted testing data
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py       # Dataset creation, tokenization, tagging
│   ├── evaluation.py          # Precision, recall, F1, classification reports
│   └── timeline.py            # Timeline extraction and ordering
├── models/
│   ├── __init__.py
│   ├── distilbert_ner.py      # DistilBERT token classification model
│   └── bilstm_crf.py          # BiLSTM-CRF model
├── train_distilbert.py        # Training script for DistilBERT
├── train_bilstm.py            # Training script for BiLSTM-CRF
├── generate_timeline.py       # Run inference and build timeline
├── evaluate_models.py         # Compare models and generate metrics
├── run_all.py                 # End-to-end pipeline
├── outputs/
│   ├── timeline_distilbert.txt
│   ├── timeline_bilstm.txt
│   ├── timeline_spacy.txt     # SpaCy baseline
│   └── evaluation_report.txt
└── website/
    └── index.html             # Project website for submission
```

---

## Setup & Installation

### Prerequisites
- Python 3.9+
- CUDA-capable GPU recommended (CPU works but is slower)

### Install Dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

## How to Run

### Option 1: Run the Full Pipeline

```bash
python run_all.py
```

This will:
1. Preprocess and tag the training dataset
2. Train the DistilBERT model
3. Train the BiLSTM-CRF model
4. Run SpaCy baseline
5. Generate timelines from all three approaches
6. Evaluate and compare results
7. Save everything to `outputs/`

### Option 2: Run Steps Individually

```bash
# Step 1: Preprocess data
python utils/preprocessing.py

# Step 2: Train DistilBERT
python train_distilbert.py

# Step 3: Train BiLSTM-CRF
python train_bilstm.py

# Step 4: Generate timelines and evaluate
python generate_timeline.py
python evaluate_models.py
```

### Option 3: Quick Demo (no training)

If you just want to see the timeline generation using SpaCy (no GPU needed):

```bash
python generate_timeline.py --spacy-only
```

---

## Key Improvements Over Prior Work

| Aspect | Previous Version | This Version |
|--------|-----------------|--------------|
| **Data Preprocessing** | Manual, fragile CSV parsing | Robust pipeline with BIO tagging scheme |
| **DistilBERT Model** | Basic linear head | Linear head + dropout + proper label alignment for subword tokens |
| **BiLSTM Model** | Toy model with 2 training examples | Full BiLSTM-CRF with character embeddings, pretrained GloVe, trained on real data |
| **Evaluation** | Manual comparison of ~10 dates | Automated seqeval-based evaluation: token-level P/R/F1, entity-level metrics, per-tag breakdown |
| **Timeline Quality** | Only YYYY format, missed many dates | Handles YYYY, "Month YYYY", "Month Day, YYYY", decade references, century references |
| **Code Quality** | Scattered notebooks with hardcoded paths | Modular, configurable, reproducible Python package |
| **Reproducibility** | Required specific local machine paths | Config-driven, works on any machine with `requirements.txt` |

---

## Evaluation Metrics

Models are evaluated on:
- **Token-level**: Precision, Recall, F1-score per entity tag (BIO scheme)
- **Entity-level**: Exact-match and partial-match F1 for DATE entities
- **Timeline quality**: Number of valid timeline entries, chronological correctness, coverage vs. manually annotated ground truth

---

## Website

The `website/index.html` file is a self-contained project page. To host it:

### Option A: GitHub Pages (Recommended)
1. Create a GitHub repository (e.g., `capstone-ner-timeline`)
2. Push all project files
3. Go to Settings → Pages → Source: main branch, folder: `/website`
4. Your site will be at `https://yourusername.github.io/capstone-ner-timeline/`

### Option B: Temple University Web Hosting
1. Log into your Temple CIS account
2. Upload `website/index.html` and associated files to `~/public_html/capstone/`
3. Accessible at `https://cis.temple.edu/~tuid/capstone/`

### Option C: Free Hosting (Netlify)
1. Go to https://app.netlify.com/drop
2. Drag and drop the `website/` folder
3. Get a free URL instantly

---

## Dependencies

See `requirements.txt`. Key libraries:
- `torch` — Deep learning framework
- `transformers` — Hugging Face DistilBERT
- `spacy` — NER baseline and data labeling
- `seqeval` — Sequence labeling evaluation
- `scikit-learn` — Metrics and utilities
- `pandas` — Data handling
- `matplotlib` — Visualization

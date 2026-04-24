"""
Configuration and hyperparameters for the NER Timeline project.
"""
import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")

TRAIN_TXT = os.path.join(DATA_DIR, "TrainingDataset.txt")
TRAIN_CSV = os.path.join(DATA_DIR, "TrainingDataset.csv")
TEST_TXT = os.path.join(DATA_DIR, "5chapter_set.txt")
TEST_CSV = os.path.join(DATA_DIR, "5chapter_set.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ─── NER Tag Set (BIO scheme) ────────────────────────────────────────────────
# We use BIO tagging for proper entity boundary detection
BIO_TAGS = [
    "O",            # Outside any entity
    "B-PERSON",  "I-PERSON",
    "B-ORG",     "I-ORG",
    "B-GPE",     "I-GPE",
    "B-DATE",    "I-DATE",
    "B-NORP",    "I-NORP",
    "B-LOC",     "I-LOC",
    "B-EVENT",   "I-EVENT",
    "B-CARDINAL","I-CARDINAL",
    "B-ORDINAL", "I-ORDINAL",
    "B-MONEY",   "I-MONEY",
    "B-TIME",    "I-TIME",
    "B-WORK_OF_ART", "I-WORK_OF_ART",
    "B-LAW",     "I-LAW",
    "B-QUANTITY","I-QUANTITY",
    "B-PERCENT", "I-PERCENT",
    "B-FAC",     "I-FAC",
    "B-PRODUCT", "I-PRODUCT",
    "B-LANGUAGE","I-LANGUAGE",
]
TAG2IDX = {tag: idx for idx, tag in enumerate(BIO_TAGS)}
IDX2TAG = {idx: tag for tag, idx in TAG2IDX.items()}
NUM_TAGS = len(BIO_TAGS)

# ─── DistilBERT Hyperparameters ──────────────────────────────────────────────
DISTILBERT_MODEL_NAME = "distilbert-base-uncased"
DISTILBERT_MAX_LEN = 256
DISTILBERT_BATCH_SIZE = 32
DISTILBERT_EPOCHS = 8
DISTILBERT_LR = 3e-5
DISTILBERT_WEIGHT_DECAY = 1e-4
DISTILBERT_WARMUP_RATIO = 0.1
DISTILBERT_DROPOUT = 0.2

# ─── BiLSTM-CRF Hyperparameters ─────────────────────────────────────────────
BILSTM_EMBEDDING_DIM = 100
BILSTM_CHAR_EMBEDDING_DIM = 30
BILSTM_CHAR_HIDDEN_DIM = 50
BILSTM_HIDDEN_DIM = 256
BILSTM_NUM_LAYERS = 2
BILSTM_DROPOUT = 0.5
BILSTM_LR = 0.001
BILSTM_BATCH_SIZE = 64
BILSTM_EPOCHS = 20
BILSTM_MAX_LEN = 200

# ─── General ─────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
TRAIN_VAL_SPLIT = 0.9
DEVICE = "cuda"  # Will fall back to cpu if unavailable

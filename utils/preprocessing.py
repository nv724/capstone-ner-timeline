"""
Data preprocessing pipeline for NER Timeline project.

Handles:
- Raw text → SpaCy NER tagging → BIO-formatted CSV
- Loading tagged data for model training
- DistilBERT tokenization with subword label alignment
- BiLSTM vocabulary building and sequence encoding
"""
import os
import re
import csv
import ast
import json
import random
from typing import List, Tuple, Dict, Optional

import spacy
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

# ─── Text → BIO-Tagged CSV ──────────────────────────────────────────────────

def raw_text_to_bio_csv(input_txt: str, output_csv: str, spacy_model: str = "en_core_web_sm"):
    """
    Read raw text, run SpaCy NER, and produce a CSV with columns:
        tokens  (JSON list of strings)
        bio_tags (JSON list of BIO tag strings)
    """
    nlp = spacy.load(spacy_model)
    nlp.max_length = 5_000_000  # handle large texts

    with open(input_txt, "r", encoding="utf-8") as f:
        text = f.read()

    doc = nlp(text)
    rows = []

    for sent in doc.sents:
        tokens = []
        bio_tags = []
        for token in sent:
            if token.is_space:
                continue
            tokens.append(token.text)
            if token.ent_iob_ == "O":
                bio_tags.append("O")
            else:
                # Convert SpaCy's IOB to standard BIO
                prefix = "B" if token.ent_iob_ == "B" else "I"
                tag = f"{prefix}-{token.ent_type_}"
                bio_tags.append(tag)

        if tokens:
            rows.append({"tokens": json.dumps(tokens), "bio_tags": json.dumps(bio_tags)})

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"[Preprocessing] Wrote {len(df)} sentences to {output_csv}")
    return df


def prepare_test_csv(input_txt: str, output_csv: str):
    """
    Prepare testing dataset: tokenize into sentences with empty (O) tags.
    """
    with open(input_txt, "r", encoding="utf-8") as f:
        text = f.read()

    nlp = spacy.load("en_core_web_sm")
    nlp.max_length = 5_000_000
    doc = nlp(text)
    rows = []

    for sent in doc.sents:
        tokens = [t.text for t in sent if not t.is_space]
        tags = ["O"] * len(tokens)
        if tokens:
            rows.append({"tokens": json.dumps(tokens), "bio_tags": json.dumps(tags)})

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"[Preprocessing] Wrote {len(df)} test sentences to {output_csv}")
    return df


# ─── Load Tagged CSV ─────────────────────────────────────────────────────────

def load_bio_csv(csv_path: str) -> List[Tuple[List[str], List[str]]]:
    """Load CSV and return list of (tokens, bio_tags) tuples."""
    df = pd.read_csv(csv_path)
    data = []
    for _, row in df.iterrows():
        tokens = json.loads(row["tokens"])
        tags = json.loads(row["bio_tags"])
        assert len(tokens) == len(tags), f"Length mismatch: {len(tokens)} vs {len(tags)}"
        data.append((tokens, tags))
    return data


def filter_known_tags(data, tag2idx):
    """Remove tags not in our tag set, replacing with 'O'."""
    filtered = []
    for tokens, tags in data:
        clean_tags = [t if t in tag2idx else "O" for t in tags]
        filtered.append((tokens, clean_tags))
    return filtered


# ─── DistilBERT Dataset ──────────────────────────────────────────────────────

class DistilBertNERDataset(Dataset):
    """
    Tokenizes text with DistilBERT tokenizer and aligns BIO labels
    to subword tokens. First subword gets the original label;
    subsequent subwords get -100 (ignored by CrossEntropyLoss).
    """
    def __init__(self, data, tokenizer, tag2idx, max_len=256):
        self.data = data
        self.tokenizer = tokenizer
        self.tag2idx = tag2idx
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        tokens, tags = self.data[idx]

        # Tokenize each word and track alignment
        input_ids = [self.tokenizer.cls_token_id]
        label_ids = [-100]  # CLS token

        for word, tag in zip(tokens, tags):
            word_tokens = self.tokenizer.encode(word, add_special_tokens=False)
            if not word_tokens:
                continue
            input_ids.extend(word_tokens)
            # First subword gets the real label, rest get -100
            label_ids.append(self.tag2idx.get(tag, 0))
            label_ids.extend([-100] * (len(word_tokens) - 1))

        # Add SEP and truncate
        input_ids.append(self.tokenizer.sep_token_id)
        label_ids.append(-100)

        # Truncate
        input_ids = input_ids[: self.max_len]
        label_ids = label_ids[: self.max_len]

        # Attention mask
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(label_ids, dtype=torch.long),
        }


def distilbert_collate_fn(batch):
    """Pad batch to uniform length."""
    input_ids = pad_sequence([b["input_ids"] for b in batch], batch_first=True, padding_value=0)
    attention_mask = pad_sequence([b["attention_mask"] for b in batch], batch_first=True, padding_value=0)
    labels = pad_sequence([b["labels"] for b in batch], batch_first=True, padding_value=-100)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# ─── BiLSTM Dataset ──────────────────────────────────────────────────────────

class BiLSTMNERDataset(Dataset):
    """
    Encodes tokens as word indices + character index sequences.
    """
    def __init__(self, data, word2idx, char2idx, tag2idx, max_len=200, max_word_len=30):
        self.data = data
        self.word2idx = word2idx
        self.char2idx = char2idx
        self.tag2idx = tag2idx
        self.max_len = max_len
        self.max_word_len = max_word_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        tokens, tags = self.data[idx]
        tokens = tokens[: self.max_len]
        tags = tags[: self.max_len]

        word_ids = [self.word2idx.get(w.lower(), self.word2idx.get("<UNK>", 1)) for w in tokens]
        tag_ids = [self.tag2idx.get(t, 0) for t in tags]

        # Character ids per word
        char_ids = []
        for w in tokens:
            chars = [self.char2idx.get(c, self.char2idx.get("<UNK>", 1)) for c in w[: self.max_word_len]]
            char_ids.append(chars)

        return {
            "word_ids": word_ids,
            "char_ids": char_ids,
            "tag_ids": tag_ids,
            "length": len(tokens),
        }


def bilstm_collate_fn(batch):
    """Pad word ids, char ids, and tags."""
    max_seq = max(b["length"] for b in batch)
    max_word = 30

    word_ids = torch.zeros(len(batch), max_seq, dtype=torch.long)
    tag_ids = torch.zeros(len(batch), max_seq, dtype=torch.long)
    char_ids = torch.zeros(len(batch), max_seq, max_word, dtype=torch.long)
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)

    for i, b in enumerate(batch):
        seq_len = b["length"]
        word_ids[i, :seq_len] = torch.tensor(b["word_ids"])
        tag_ids[i, :seq_len] = torch.tensor(b["tag_ids"])
        for j, chars in enumerate(b["char_ids"]):
            clen = min(len(chars), max_word)
            char_ids[i, j, :clen] = torch.tensor(chars[:clen])

    return {"word_ids": word_ids, "char_ids": char_ids, "tag_ids": tag_ids, "lengths": lengths}


def build_vocab(data):
    """Build word and character vocabularies from training data."""
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    char2idx = {"<PAD>": 0, "<UNK>": 1}

    for tokens, _ in data:
        for word in tokens:
            w = word.lower()
            if w not in word2idx:
                word2idx[w] = len(word2idx)
            for c in word:
                if c not in char2idx:
                    char2idx[c] = len(char2idx)

    return word2idx, char2idx


# ─── CLI Entry Point ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import TRAIN_TXT, TRAIN_CSV, TEST_TXT, TEST_CSV

    print("=" * 60)
    print("Preprocessing Pipeline")
    print("=" * 60)

    if os.path.exists(TRAIN_TXT):
        print("\n[1/2] Tagging training data with SpaCy...")
        raw_text_to_bio_csv(TRAIN_TXT, TRAIN_CSV)
    else:
        print(f"[1/2] Training text not found at {TRAIN_TXT}, skipping.")

    if os.path.exists(TEST_TXT):
        print("\n[2/2] Preparing test data...")
        prepare_test_csv(TEST_TXT, TEST_CSV)
    else:
        print(f"[2/2] Test text not found at {TEST_TXT}, skipping.")

    print("\nDone.")

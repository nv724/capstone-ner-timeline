"""
Generate timelines from the test dataset using all three approaches:
1. SpaCy baseline
2. DistilBERT model
3. BiLSTM-CRF model

Usage:
    python generate_timeline.py              # All models
    python generate_timeline.py --spacy-only # Just SpaCy (no GPU needed)
"""
import os
import sys
import json
import argparse
import torch
from transformers import DistilBertTokenizerFast

from config import *
from utils.preprocessing import load_bio_csv, filter_known_tags, build_vocab
from utils.timeline import build_spacy_timeline, build_timeline_from_predictions, save_timeline
from models.distilbert_ner import DistilBertNER
from models.bilstm_crf import BiLSTMCRF


def generate_spacy_timeline():
    """Generate timeline using SpaCy pretrained model."""
    print("\n[Timeline] Generating SpaCy baseline timeline...")
    with open(TEST_TXT, "r", encoding="utf-8") as f:
        text = f.read()
    timeline = build_spacy_timeline(text)
    out_path = os.path.join(OUTPUT_DIR, "timeline_spacy.txt")
    save_timeline(timeline, out_path)
    return timeline


def run_distilbert_inference():
    """Run DistilBERT model on test data and extract timeline."""
    print("\n[Timeline] Running DistilBERT inference...")
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

    model_path = os.path.join(MODEL_DIR, "distilbert_ner_best.pt")
    if not os.path.exists(model_path):
        print("  DistilBERT model not found. Train it first with: python train_distilbert.py")
        return []

    tokenizer = DistilBertTokenizerFast.from_pretrained(DISTILBERT_MODEL_NAME)
    model = DistilBertNER(DISTILBERT_MODEL_NAME, NUM_TAGS, dropout=0.0).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Load test data
    import spacy
    nlp = spacy.load("en_core_web_sm")
    nlp.max_length = 5_000_000
    with open(TEST_TXT, "r", encoding="utf-8") as f:
        text = f.read()
    doc = nlp(text)

    all_tokens, all_tags, all_sentences = [], [], []

    with torch.no_grad():
        for sent in doc.sents:
            tokens = [t.text for t in sent if not t.is_space]
            if not tokens:
                continue
            sentence_text = sent.text.strip()

            # Tokenize for DistilBERT
            input_ids = [tokenizer.cls_token_id]
            word_token_map = []  # maps each word to its subword range
            for word in tokens:
                subwords = tokenizer.encode(word, add_special_tokens=False)
                if not subwords:
                    word_token_map.append((len(input_ids), len(input_ids)))
                    continue
                word_token_map.append((len(input_ids), len(input_ids) + len(subwords)))
                input_ids.extend(subwords)
            input_ids.append(tokenizer.sep_token_id)

            # Truncate
            input_ids = input_ids[:DISTILBERT_MAX_LEN]
            attention_mask = [1] * len(input_ids)

            ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
            mask_tensor = torch.tensor([attention_mask], dtype=torch.long, device=device)

            preds = model.predict(ids_tensor, mask_tensor)[0]

            # Map subword predictions back to word-level
            word_tags = []
            for start, end in word_token_map:
                if start < len(preds):
                    tag_idx = preds[start].item()
                    word_tags.append(IDX2TAG.get(tag_idx, "O"))
                else:
                    word_tags.append("O")

            all_tokens.append(tokens)
            all_tags.append(word_tags)
            all_sentences.append(sentence_text)

    timeline = build_timeline_from_predictions(all_tokens, all_tags, all_sentences)
    out_path = os.path.join(OUTPUT_DIR, "timeline_distilbert.txt")
    save_timeline(timeline, out_path)
    return timeline


def run_bilstm_inference():
    """Run BiLSTM-CRF model on test data and extract timeline."""
    print("\n[Timeline] Running BiLSTM-CRF inference...")
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

    model_path = os.path.join(MODEL_DIR, "bilstm_crf_best.pt")
    vocab_path = os.path.join(MODEL_DIR, "bilstm_vocab.json")
    if not os.path.exists(model_path) or not os.path.exists(vocab_path):
        print("  BiLSTM-CRF model not found. Train it first with: python train_bilstm.py")
        return []

    with open(vocab_path, "r") as f:
        vocab = json.load(f)
    word2idx = vocab["word2idx"]
    char2idx = vocab["char2idx"]

    model = BiLSTMCRF(
        vocab_size=len(word2idx), num_chars=len(char2idx), num_tags=NUM_TAGS,
        word_emb_dim=BILSTM_EMBEDDING_DIM, char_emb_dim=BILSTM_CHAR_EMBEDDING_DIM,
        char_hidden_dim=BILSTM_CHAR_HIDDEN_DIM, hidden_dim=BILSTM_HIDDEN_DIM,
        num_layers=BILSTM_NUM_LAYERS, dropout=0.0,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Load test sentences
    import spacy
    nlp = spacy.load("en_core_web_sm")
    nlp.max_length = 5_000_000
    with open(TEST_TXT, "r", encoding="utf-8") as f:
        text = f.read()
    doc = nlp(text)

    all_tokens, all_tags, all_sentences = [], [], []

    with torch.no_grad():
        for sent in doc.sents:
            tokens = [t.text for t in sent if not t.is_space]
            if not tokens:
                continue
            tokens = tokens[:BILSTM_MAX_LEN]
            sentence_text = sent.text.strip()

            word_ids = [word2idx.get(w.lower(), word2idx.get("<UNK>", 1)) for w in tokens]
            char_ids_list = []
            max_word_len = 30
            for w in tokens:
                cids = [char2idx.get(c, char2idx.get("<UNK>", 1)) for c in w[:max_word_len]]
                cids += [0] * (max_word_len - len(cids))
                char_ids_list.append(cids)

            word_tensor = torch.tensor([word_ids], dtype=torch.long, device=device)
            char_tensor = torch.tensor([char_ids_list], dtype=torch.long, device=device)
            length_tensor = torch.tensor([len(tokens)], dtype=torch.long, device=device)

            paths = model.predict(word_tensor, char_tensor, length_tensor)
            pred_tags = [IDX2TAG.get(p, "O") for p in paths[0]]

            all_tokens.append(tokens)
            all_tags.append(pred_tags)
            all_sentences.append(sentence_text)

    timeline = build_timeline_from_predictions(all_tokens, all_tags, all_sentences)
    out_path = os.path.join(OUTPUT_DIR, "timeline_bilstm.txt")
    save_timeline(timeline, out_path)
    return timeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spacy-only", action="store_true", help="Only generate SpaCy baseline")
    args = parser.parse_args()

    generate_spacy_timeline()
    if not args.spacy_only:
        run_distilbert_inference()
        run_bilstm_inference()
    print("\n[Timeline] Done. Check outputs/ directory.")

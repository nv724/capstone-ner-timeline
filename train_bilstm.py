"""
Train BiLSTM-CRF NER model.
"""
import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import matplotlib.pyplot as plt

from config import *
from utils.preprocessing import load_bio_csv, filter_known_tags, build_vocab, BiLSTMNERDataset, bilstm_collate_fn
from utils.evaluation import compute_ner_metrics
from models.bilstm_crf import BiLSTMCRF


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train():
    set_seed(RANDOM_SEED)
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"[BiLSTM-CRF] Using device: {device}")

    # Load data
    print("[BiLSTM-CRF] Loading training data...")
    data = load_bio_csv(TRAIN_CSV)
    data = filter_known_tags(data, TAG2IDX)
    print(f"[BiLSTM-CRF] Loaded {len(data)} sentences")

    # Build vocab
    word2idx, char2idx = build_vocab(data)
    print(f"[BiLSTM-CRF] Vocab size: {len(word2idx)} words, {len(char2idx)} chars")

    # Save vocab for inference
    import json
    with open(os.path.join(MODEL_DIR, "bilstm_vocab.json"), "w") as f:
        json.dump({"word2idx": word2idx, "char2idx": char2idx}, f)

    # Dataset
    dataset = BiLSTMNERDataset(data, word2idx, char2idx, TAG2IDX, max_len=BILSTM_MAX_LEN)

    val_size = int(len(dataset) * (1 - TRAIN_VAL_SPLIT))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=BILSTM_BATCH_SIZE, shuffle=True, collate_fn=bilstm_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BILSTM_BATCH_SIZE, shuffle=False, collate_fn=bilstm_collate_fn)

    # Model
    model = BiLSTMCRF(
        vocab_size=len(word2idx),
        num_chars=len(char2idx),
        num_tags=NUM_TAGS,
        word_emb_dim=BILSTM_EMBEDDING_DIM,
        char_emb_dim=BILSTM_CHAR_EMBEDDING_DIM,
        char_hidden_dim=BILSTM_CHAR_HIDDEN_DIM,
        hidden_dim=BILSTM_HIDDEN_DIM,
        num_layers=BILSTM_NUM_LAYERS,
        dropout=BILSTM_DROPOUT,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=BILSTM_LR)

    # Training
    train_losses, val_losses = [], []
    best_f1 = 0
    best_model_path = os.path.join(MODEL_DIR, "bilstm_crf_best.pt")

    print(f"[BiLSTM-CRF] Training for {BILSTM_EPOCHS} epochs...")
    for epoch in range(BILSTM_EPOCHS):
        model.train()
        epoch_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{BILSTM_EPOCHS}"):
            word_ids = batch["word_ids"].to(device)
            char_ids = batch["char_ids"].to(device)
            tag_ids = batch["tag_ids"].to(device)
            lengths = batch["lengths"].to(device)

            loss = model(word_ids, char_ids, tag_ids, lengths)
            epoch_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        avg_train_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        val_loss = 0
        all_true, all_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                word_ids = batch["word_ids"].to(device)
                char_ids = batch["char_ids"].to(device)
                tag_ids = batch["tag_ids"].to(device)
                lengths = batch["lengths"].to(device)

                loss = model(word_ids, char_ids, tag_ids, lengths)
                val_loss += loss.item()

                paths = model.predict(word_ids, char_ids, lengths)
                for i, path in enumerate(paths):
                    length = lengths[i].item()
                    true_seq = [IDX2TAG.get(tag_ids[i][j].item(), "O") for j in range(length)]
                    pred_seq = [IDX2TAG.get(path[j], "O") for j in range(length)]
                    all_true.append(true_seq)
                    all_pred.append(pred_seq)

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        metrics = compute_ner_metrics(all_true, all_pred)
        f1 = metrics["f1"]
        print(f"  Epoch {epoch+1}: train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f} val_f1={f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), best_model_path)
            print(f"  → Saved best model (F1={f1:.4f})")

    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(train_losses)+1), train_losses, label="Train Loss")
    plt.plot(range(1, len(val_losses)+1), val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("BiLSTM-CRF Training & Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "bilstm_loss.png"), dpi=150)
    plt.close()
    print(f"[BiLSTM-CRF] Training complete. Best F1: {best_f1:.4f}")

    return model, word2idx, char2idx, metrics


if __name__ == "__main__":
    train()

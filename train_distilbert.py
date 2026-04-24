"""
Train DistilBERT NER model.
"""
import os
import sys
import json
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from transformers import DistilBertTokenizerFast, get_linear_schedule_with_warmup
from tqdm import tqdm
import matplotlib.pyplot as plt

from config import *
from utils.preprocessing import load_bio_csv, filter_known_tags, DistilBertNERDataset, distilbert_collate_fn
from utils.evaluation import compute_ner_metrics
from models.distilbert_ner import DistilBertNER


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train():
    set_seed(RANDOM_SEED)
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"[DistilBERT] Using device: {device}")

    # Load data
    print("[DistilBERT] Loading training data...")
    data = load_bio_csv(TRAIN_CSV)
    data = filter_known_tags(data, TAG2IDX)
    print(f"[DistilBERT] Loaded {len(data)} sentences")

    # Tokenizer
    tokenizer = DistilBertTokenizerFast.from_pretrained(DISTILBERT_MODEL_NAME)

    # Dataset
    dataset = DistilBertNERDataset(data, tokenizer, TAG2IDX, max_len=DISTILBERT_MAX_LEN)

    # Train/val split
    val_size = int(len(dataset) * (1 - TRAIN_VAL_SPLIT))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=DISTILBERT_BATCH_SIZE, shuffle=True, collate_fn=distilbert_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=DISTILBERT_BATCH_SIZE, shuffle=False, collate_fn=distilbert_collate_fn)

    # Model
    model = DistilBertNER(DISTILBERT_MODEL_NAME, NUM_TAGS, dropout=DISTILBERT_DROPOUT).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=DISTILBERT_LR, weight_decay=DISTILBERT_WEIGHT_DECAY)

    total_steps = len(train_loader) * DISTILBERT_EPOCHS
    warmup_steps = int(total_steps * DISTILBERT_WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Training loop
    train_losses, val_losses = [], []
    best_f1 = 0
    best_model_path = os.path.join(MODEL_DIR, "distilbert_ner_best.pt")

    print(f"[DistilBERT] Training for {DISTILBERT_EPOCHS} epochs...")
    for epoch in range(DISTILBERT_EPOCHS):
        model.train()
        epoch_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{DISTILBERT_EPOCHS}"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            out = model(input_ids, attention_mask, labels)
            loss = out["loss"]
            epoch_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        avg_train_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        val_loss = 0
        all_true, all_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                out = model(input_ids, attention_mask, labels)
                val_loss += out["loss"].item()

                preds = torch.argmax(out["logits"], dim=-1)
                for i in range(labels.size(0)):
                    true_seq, pred_seq = [], []
                    for j in range(labels.size(1)):
                        if labels[i][j].item() != -100:
                            true_seq.append(IDX2TAG.get(labels[i][j].item(), "O"))
                            pred_seq.append(IDX2TAG.get(preds[i][j].item(), "O"))
                    if true_seq:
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

    # Plot losses
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(train_losses)+1), train_losses, label="Train Loss")
    plt.plot(range(1, len(val_losses)+1), val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("DistilBERT Training & Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "distilbert_loss.png"), dpi=150)
    plt.close()
    print(f"[DistilBERT] Training complete. Best F1: {best_f1:.4f}")

    # Save final metrics
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    return model, tokenizer, metrics


if __name__ == "__main__":
    train()

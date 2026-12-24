"""Custom PyTorch BiLSTM + Additive Attention classifier trained from scratch on GPU."""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.data_utils import (
    EVAL_DIR,
    LABEL_NAMES,
    MODELS_DIR,
    load_tweet_eval_sentiment,
    load_youtube_domain_test,
    preprocess_cleaned,
)

SEED = 42
PAD_IDX = 0
UNK_IDX = 1


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_vocab(texts: list[str], max_vocab: int = 25000, min_freq: int = 2) -> dict[str, int]:
    counter = Counter()
    for t in texts:
        counter.update(t.split())
    vocab = {"<PAD>": PAD_IDX, "<UNK>": UNK_IDX}
    for word, freq in counter.most_common(max_vocab - 2):
        if freq < min_freq:
            break
        vocab[word] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int = 64) -> list[int]:
    tokens = text.split()[:max_len]
    ids = [vocab.get(tok, UNK_IDX) for tok in tokens]
    if not ids:
        ids = [UNK_IDX]
    if len(ids) < max_len:
        ids.extend([PAD_IDX] * (max_len - len(ids)))
    return ids


class TextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: dict[str, int], max_len: int = 64):
        self.encodings = [encode_text(t, vocab, max_len) for t in texts]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.encodings[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class BiLSTMAttentionClassifier(nn.Module):
    """2-Layer Bidirectional LSTM with masked additive self-attention pooling."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.embed_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.attn_vec = nn.Linear(hidden_dim, 1, bias=False)
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != PAD_IDX).float()
        emb = self.embed_drop(self.embedding(input_ids))
        out, _ = self.lstm(emb)  # (B, L, 2H)

        # Additive attention with padding mask
        energy = torch.tanh(self.attn_proj(out))
        scores = self.attn_vec(energy).squeeze(-1)  # (B, L)
        scores = scores.masked_fill(mask == 0, -1e9)
        attn_weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (B, L, 1)

        context = torch.sum(out * attn_weights, dim=1)  # (B, 2H)
        return self.fc(self.norm(context))


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(y.cpu().numpy().tolist())

    avg_loss = total_loss / len(all_labels)
    metrics = {
        "loss": round(avg_loss, 4),
        "accuracy": round(float(accuracy_score(all_labels, all_preds)), 4),
        "macro_f1": round(float(f1_score(all_labels, all_preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(all_labels, all_preds, average="weighted")), 4),
    }
    return metrics, all_preds, all_labels


def train_bilstm() -> None:
    set_seed(SEED)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Training Custom BiLSTM + Attention from Scratch on {device.upper()} ===")

    splits = load_tweet_eval_sentiment()
    yt_df = load_youtube_domain_test()

    x_train = [preprocess_cleaned(t, demojize=True) for t in splits["train"]["text"]]
    y_train = splits["train"]["label"].tolist()
    x_val = [preprocess_cleaned(t, demojize=True) for t in splits["validation"]["text"]]
    y_val = splits["validation"]["label"].tolist()
    x_test = [preprocess_cleaned(t, demojize=True) for t in splits["test"]["text"]]
    y_test = splits["test"]["label"].tolist()
    x_yt = [preprocess_cleaned(t, demojize=True) for t in yt_df["text"]]
    y_yt = yt_df["label"].tolist()

    max_len = 64
    vocab = build_vocab(x_train, max_vocab=25000, min_freq=2)
    print(f"Vocabulary size: {len(vocab):,} tokens")

    train_loader = DataLoader(TextDataset(x_train, y_train, vocab, max_len), batch_size=128, shuffle=True)
    val_loader = DataLoader(TextDataset(x_val, y_val, vocab, max_len), batch_size=256)
    test_loader = DataLoader(TextDataset(x_test, y_test, vocab, max_len), batch_size=256)
    yt_loader = DataLoader(TextDataset(x_yt, y_yt, vocab, max_len), batch_size=64)

    # Inverse class-frequency weights for imbalanced classes
    class_counts = np.bincount(y_train, minlength=3).astype(np.float32)
    class_weights = class_counts.sum() / (3.0 * class_counts)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    print(f"Class weights: {np.round(class_weights, 3).tolist()}")

    config = {
        "vocab_size": len(vocab),
        "embed_dim": 128,
        "hidden_dim": 128,
        "num_layers": 2,
        "num_classes": 3,
        "dropout": 0.35,
        "max_len": max_len,
    }
    model = BiLSTMAttentionClassifier(
        vocab_size=config["vocab_size"],
        embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        num_classes=config["num_classes"],
        dropout=config["dropout"],
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    best_val_f1 = -1.0
    best_state = None
    patience = 3
    no_improve = 0
    history = []

    for epoch in range(1, 11):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item() * x.size(0)

        train_loss = running_loss / len(y_train)
        val_metrics, _, _ = evaluate_loader(model, val_loader, criterion, device)
        scheduler.step(val_metrics["macro_f1"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": val_metrics["loss"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_accuracy": val_metrics["accuracy"],
            }
        )
        print(
            f"  Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} "
            f"| Val Acc: {val_metrics['accuracy']:.4f} | Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping triggered at epoch {epoch}.")
                break

    model.load_state_dict(best_state)
    model.to(device)
    val_metrics, _, _ = evaluate_loader(model, val_loader, criterion, device)
    test_metrics, _, _ = evaluate_loader(model, test_loader, criterion, device)
    yt_metrics, yt_preds, yt_true = evaluate_loader(model, yt_loader, criterion, device)

    print(f"\n[BiLSTM+Attention] Test Macro-F1: {test_metrics['macro_f1']:.4f} | YouTube Test Macro-F1: {yt_metrics['macro_f1']:.4f}")
    print(classification_report(yt_true, yt_preds, target_names=LABEL_NAMES, digits=4))

    # Save checkpoint
    ckpt_path = MODELS_DIR / "bilstm_attention.pt"
    torch.save({"config": config, "vocab": vocab, "state_dict": best_state}, ckpt_path)

    # Plot learning curves
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    axes[0].set_title("BiLSTM + Attention: Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], marker="o", color="#16a34a", label="Val Macro-F1")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], marker="s", color="#2563eb", label="Val Accuracy")
    axes[1].set_title("BiLSTM + Attention: Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(EVAL_DIR / "bilstm_learning_curves.png", dpi=180)
    plt.close(fig)

    out = {
        "model": "BiLSTM + Additive Attention (From Scratch)",
        "device": device,
        "train_seconds": round(time.time() - t0, 1),
        "best_val_macro_f1": round(best_val_f1, 4),
        "val": val_metrics,
        "test": test_metrics,
        "youtube_test": yt_metrics,
        "history": history,
    }
    with (EVAL_DIR / "bilstm_results.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved BiLSTM checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    train_bilstm()

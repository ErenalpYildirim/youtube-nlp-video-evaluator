"""Fine-tune base DistilRoBERTa on 3-class sentiment with LR sweep, class weights, and FP16."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.data_utils import (
    EVAL_DIR,
    ID2LABEL,
    LABEL2ID,
    LABEL_NAMES,
    MODELS_DIR,
    load_tweet_eval_sentiment,
    load_youtube_domain_test,
    preprocess_transformer,
)

BASE_MODEL_NAME = "distilroberta-base"
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SentimentTokenDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = 96):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


@torch.no_grad()
def evaluate_transformer(model, loader, criterion, device: str):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    use_amp = device == "cuda"

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / len(all_labels)
    metrics = {
        "loss": round(avg_loss, 4),
        "accuracy": round(float(accuracy_score(all_labels, all_preds)), 4),
        "macro_f1": round(float(f1_score(all_labels, all_preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(all_labels, all_preds, average="weighted")), 4),
    }
    return metrics, all_preds, all_labels


def _build_model(device: str):
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    return model.to(device)


def run_lr_sweep(
    x_train: list[str],
    y_train: list[int],
    val_loader: DataLoader,
    tokenizer,
    criterion: nn.Module,
    device: str,
) -> float:
    """Fast 1-epoch learning rate sweep on a 10,000-sample stratified subset."""
    print("\n=== Phase 1: Learning Rate Hyperparameter Sweep (10,000 stratified subset, 1 epoch) ===")
    sub_x, _, sub_y, _ = train_test_split(
        x_train, y_train, train_size=10000, stratify=y_train, random_state=SEED
    )
    sub_loader = DataLoader(SentimentTokenDataset(sub_x, sub_y, tokenizer, max_length=96), batch_size=64, shuffle=True)

    candidate_lrs = [2e-5, 3e-5, 5e-5]
    sweep_results = []
    use_amp = device == "cuda"

    for lr in candidate_lrs:
        set_seed(SEED)
        model = _build_model(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=int(0.1 * len(sub_loader)), num_training_steps=len(sub_loader)
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        model.train()
        for batch in sub_loader:
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                loss = criterion(logits, batch["labels"].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        val_m, _, _ = evaluate_transformer(model, val_loader, criterion, device)
        print(f"  LR={lr:.0e} | Val Loss: {val_m['loss']:.4f} | Val Acc: {val_m['accuracy']:.4f} | Val Macro-F1: {val_m['macro_f1']:.4f}")
        sweep_results.append({"learning_rate": lr, **val_m})
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    best = max(sweep_results, key=lambda r: r["macro_f1"])
    with (EVAL_DIR / "lr_sweep_results.json").open("w", encoding="utf-8") as fh:
        json.dump({"selected_lr": best["learning_rate"], "trials": sweep_results}, fh, indent=2)
    print(f"  -> Selected optimal learning rate: {best['learning_rate']:.0e}")
    return float(best["learning_rate"])


def train_distilroberta() -> None:
    set_seed(SEED)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"=== Fine-Tuning {BASE_MODEL_NAME} on {device.upper()} (FP16={use_amp}) ===")

    splits = load_tweet_eval_sentiment()
    yt_df = load_youtube_domain_test()

    x_train = [preprocess_transformer(t) for t in splits["train"]["text"]]
    y_train = splits["train"]["label"].tolist()
    x_val = [preprocess_transformer(t) for t in splits["validation"]["text"]]
    y_val = splits["validation"]["label"].tolist()
    x_test = [preprocess_transformer(t) for t in splits["test"]["text"]]
    y_test = splits["test"]["label"].tolist()
    x_yt = [preprocess_transformer(t) for t in yt_df["text"]]
    y_yt = yt_df["label"].tolist()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    val_loader = DataLoader(SentimentTokenDataset(x_val, y_val, tokenizer, max_length=96), batch_size=128)
    test_loader = DataLoader(SentimentTokenDataset(x_test, y_test, tokenizer, max_length=96), batch_size=128)
    yt_loader = DataLoader(SentimentTokenDataset(x_yt, y_yt, tokenizer, max_length=96), batch_size=64)

    # Mildly tempered class weights to improve minority-class recall without hurting accuracy
    class_counts = np.bincount(y_train, minlength=3).astype(np.float32)
    raw_weights = class_counts.sum() / (3.0 * class_counts)
    class_weights = np.sqrt(raw_weights)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    print(f"Tempered class weights: {np.round(class_weights, 3).tolist()}")

    best_lr = run_lr_sweep(x_train, y_train, val_loader, tokenizer, criterion, device)

    print(f"\n=== Phase 2: Full Fine-Tuning on All {len(x_train):,} Samples (3 Epochs, LR={best_lr:.0e}) ===")
    set_seed(SEED)
    train_loader = DataLoader(SentimentTokenDataset(x_train, y_train, tokenizer, max_length=96), batch_size=64, shuffle=True)
    model = _build_model(device)

    epochs = 3
    total_steps = len(train_loader) * epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=best_lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    save_dir = MODELS_DIR / "distilroberta_finetuned"
    history = []

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                loss = criterion(logits, batch["labels"].to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item() * batch["labels"].size(0)

        train_loss = running_loss / len(y_train)
        val_m, _, _ = evaluate_transformer(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": val_m["loss"],
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
                "epoch_seconds": round(time.time() - ep_t0, 1),
            }
        )
        print(
            f"  Epoch {epoch}/{epochs} ({time.time() - ep_t0:.1f}s) | Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_m['loss']:.4f} | Val Acc: {val_m['accuracy']:.4f} | Val Macro-F1: {val_m['macro_f1']:.4f}"
        )

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

    # Reload best checkpoint for final evaluation
    best_model = AutoModelForSequenceClassification.from_pretrained(save_dir).to(device)
    val_m, _, _ = evaluate_transformer(best_model, val_loader, criterion, device)
    test_m, _, _ = evaluate_transformer(best_model, test_loader, criterion, device)
    yt_m, yt_preds, yt_true = evaluate_transformer(best_model, yt_loader, criterion, device)

    print(f"\n[Fine-Tuned DistilRoBERTa] Test Macro-F1: {test_m['macro_f1']:.4f} | YouTube Test Macro-F1: {yt_m['macro_f1']:.4f}")
    print(classification_report(yt_true, yt_preds, target_names=LABEL_NAMES, digits=4))

    # Plot learning curves
    ep_nums = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(ep_nums, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].plot(ep_nums, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    axes[0].set_title("Fine-Tuned DistilRoBERTa: Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].set_xticks(ep_nums)
    axes[0].legend()

    axes[1].plot(ep_nums, [h["val_macro_f1"] for h in history], marker="o", color="#16a34a", label="Val Macro-F1")
    axes[1].plot(ep_nums, [h["val_accuracy"] for h in history], marker="s", color="#2563eb", label="Val Accuracy")
    axes[1].set_title("Fine-Tuned DistilRoBERTa: Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_xticks(ep_nums)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(EVAL_DIR / "transformer_learning_curves.png", dpi=180)
    plt.close(fig)

    out = {
        "model": f"Fine-Tuned {BASE_MODEL_NAME}",
        "base_model": BASE_MODEL_NAME,
        "selected_lr": best_lr,
        "epochs": epochs,
        "device": device,
        "fp16": use_amp,
        "train_seconds": round(time.time() - t0, 1),
        "val": val_m,
        "test": test_m,
        "youtube_test": yt_m,
        "history": history,
    }
    with (EVAL_DIR / "transformer_results.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved fine-tuned DistilRoBERTa -> {save_dir}")


if __name__ == "__main__":
    train_distilroberta()

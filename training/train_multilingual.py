"""Fine-tune base XLM-RoBERTa on bilingual (English + Turkish) sentiment data with live ETA telemetry."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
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

BASE_MODEL_NAME = "xlm-roberta-base"
LIVE_STATUS_PATH = EVAL_DIR / "live_training_status.json"
SEED = 42

TR_LABEL_MAP = {"Negative": 0, "Notr": 1, "Positive": 2}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fmt_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {rem:02d}s"
    return f"{mins:02d}m {rem:02d}s"


def _write_live_status(payload: dict) -> None:
    tmp_path = LIVE_STATUS_PATH.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    tmp_path.replace(LIVE_STATUS_PATH)


class TokenizedDataset(Dataset):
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


def load_turkish_sentiment_splits(
    train_size: int = 25000, val_size: int = 2000, test_size: int = 5000
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and stratified-sample balanced Turkish 3-class sentiment data."""
    ds = load_dataset("winvoker/turkish-sentiment-analysis-dataset")
    tr_train_full = ds["train"].to_pandas()[["text", "label"]].dropna().copy()
    tr_train_full["label"] = tr_train_full["label"].map(TR_LABEL_MAP)
    tr_train_full = tr_train_full.dropna(subset=["label"]).copy()
    tr_train_full["label"] = tr_train_full["label"].astype(int)

    # Balance Turkish train across 3 classes (up to ~8333 per class -> 25,000)
    per_class = train_size // 3
    balanced_parts = []
    for cls in [0, 1, 2]:
        cls_df = tr_train_full[tr_train_full["label"] == cls]
        n_take = min(per_class, len(cls_df))
        balanced_parts.append(cls_df.sample(n=n_take, random_state=SEED))
    tr_train = pd.concat(balanced_parts, ignore_index=True).sample(frac=1.0, random_state=SEED)

    tr_test_full = ds["test"].to_pandas()[["text", "label"]].dropna().copy()
    tr_test_full["label"] = tr_test_full["label"].map(TR_LABEL_MAP)
    tr_test_full = tr_test_full.dropna(subset=["label"]).copy()
    tr_test_full["label"] = tr_test_full["label"].astype(int)

    tr_val, tr_rem = train_test_split(
        tr_test_full, train_size=val_size, stratify=tr_test_full["label"], random_state=SEED
    )
    tr_test, _ = train_test_split(
        tr_rem, train_size=test_size, stratify=tr_rem["label"], random_state=SEED
    )
    return tr_train.reset_index(drop=True), tr_val.reset_index(drop=True), tr_test.reset_index(drop=True)


def load_youtube_tr_test() -> pd.DataFrame:
    df = pd.read_csv(EVAL_DIR / "youtube_test_tr.csv").dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].str.strip().str.lower().map(LABEL2ID).astype(int)
    return df


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device: str):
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
        all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return {
        "loss": round(total_loss / len(all_labels), 4),
        "accuracy": round(float(accuracy_score(all_labels, all_preds)), 4),
        "macro_f1": round(float(f1_score(all_labels, all_preds, average="macro")), 4),
        "weighted_f1": round(float(f1_score(all_labels, all_preds, average="weighted")), 4),
    }, all_preds, all_labels


def train_multilingual_xlmr() -> None:
    set_seed(SEED)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    _write_live_status(
        {
            "status": "initializing",
            "model": f"Fine-Tuned {BASE_MODEL_NAME} (EN + TR)",
            "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
            "message": "Loading English TweetEval + Turkish Winvoker datasets and tokenizing...",
            "epoch": 0,
            "total_epochs": 3,
            "global_step": 0,
            "total_steps": 1,
            "progress_pct": 0.0,
            "elapsed_sec": 0.0,
            "elapsed_str": "00m 00s",
            "eta_sec": None,
            "eta_str": "Calculating...",
            "current_loss": None,
            "lr": 2e-5,
            "gpu_mem_mb": 0.0,
            "step_history": [],
            "epoch_history": [],
        }
    )

    print(f"=== Fine-Tuning Multilingual {BASE_MODEL_NAME} (EN + TR) on {device.upper()} ===")
    en_splits = load_tweet_eval_sentiment()
    tr_train, tr_val, tr_test = load_turkish_sentiment_splits(train_size=25000, val_size=2000, test_size=5000)
    yt_en = load_youtube_domain_test()
    yt_tr = load_youtube_tr_test()

    # Sample 25,000 stratified English training rows to match 25,000 Turkish rows (50,000 total)
    en_train, _ = train_test_split(
        en_splits["train"], train_size=25000, stratify=en_splits["train"]["label"], random_state=SEED
    )
    combined_train = pd.concat(
        [en_train[["text", "label"]], tr_train[["text", "label"]]], ignore_index=True
    ).sample(frac=1.0, random_state=SEED)

    print(
        f"Training samples: {len(combined_train):,} (25,000 EN + {len(tr_train):,} TR) | "
        f"Val: {len(en_splits['validation']):,} EN + {len(tr_val):,} TR"
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    x_train = [preprocess_transformer(t) for t in combined_train["text"]]
    y_train = combined_train["label"].tolist()

    train_ds = TokenizedDataset(x_train, y_train, tokenizer, max_length=96)
    en_val_ds = TokenizedDataset([preprocess_transformer(t) for t in en_splits["validation"]["text"]], en_splits["validation"]["label"].tolist(), tokenizer, max_length=96)
    tr_val_ds = TokenizedDataset([preprocess_transformer(t) for t in tr_val["text"]], tr_val["label"].tolist(), tokenizer, max_length=96)
    en_test_ds = TokenizedDataset([preprocess_transformer(t) for t in en_splits["test"]["text"]], en_splits["test"]["label"].tolist(), tokenizer, max_length=96)
    tr_test_ds = TokenizedDataset([preprocess_transformer(t) for t in tr_test["text"]], tr_test["label"].tolist(), tokenizer, max_length=96)
    yt_en_ds = TokenizedDataset([preprocess_transformer(t) for t in yt_en["text"]], yt_en["label"].tolist(), tokenizer, max_length=96)
    yt_tr_ds = TokenizedDataset([preprocess_transformer(t) for t in yt_tr["text"]], yt_tr["label"].tolist(), tokenizer, max_length=96)

    batch_size = 32
    grad_accum = 2
    epochs = 3

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    en_val_loader = DataLoader(en_val_ds, batch_size=128)
    tr_val_loader = DataLoader(tr_val_ds, batch_size=128)
    en_test_loader = DataLoader(en_test_ds, batch_size=128)
    tr_test_loader = DataLoader(tr_test_ds, batch_size=128)
    yt_en_loader = DataLoader(yt_en_ds, batch_size=64)
    yt_tr_loader = DataLoader(yt_tr_ds, batch_size=64)

    class_counts = np.bincount(y_train, minlength=3).astype(np.float32)
    class_weights = np.sqrt(class_counts.sum() / (3.0 * class_counts))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    ).to(device)

    steps_per_epoch = (len(train_loader) + grad_accum - 1) // grad_accum
    total_steps = steps_per_epoch * epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    save_dir = MODELS_DIR / "xlmr_multilingual_finetuned"
    best_combined_f1 = -1.0
    step_history: list[dict] = []
    epoch_history: list[dict] = []
    global_step = 0
    train_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        window_loss = 0.0
        window_batches = 0

        pbar = tqdm(
            enumerate(train_loader, start=1),
            total=len(train_loader),
            desc=f"Epoch {epoch}/{epochs}",
            dynamic_ncols=True,
        )

        for batch_idx, batch in pbar:
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                ).logits
                raw_loss = criterion(logits, batch["labels"].to(device))
                loss = raw_loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += raw_loss.item() * batch["labels"].size(0)
            window_loss += raw_loss.item()
            window_batches += 1

            if batch_idx % grad_accum == 0 or batch_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10 == 0 or global_step == total_steps:
                    elapsed = time.time() - train_start
                    steps_per_sec = global_step / max(elapsed, 1e-6)
                    remaining_steps = max(0, total_steps - global_step)
                    eta_sec = remaining_steps / max(steps_per_sec, 1e-6)
                    avg_w_loss = window_loss / max(window_batches, 1)
                    gpu_mb = torch.cuda.memory_allocated() / (1024 * 1024) if use_amp else 0.0
                    cur_lr = float(scheduler.get_last_lr()[0])

                    step_history.append({"step": global_step, "loss": round(avg_w_loss, 4)})
                    pbar.set_postfix(
                        loss=f"{avg_w_loss:.4f}",
                        eta=_fmt_duration(eta_sec),
                        lr=f"{cur_lr:.1e}",
                    )
                    _write_live_status(
                        {
                            "status": "running",
                            "model": f"Fine-Tuned {BASE_MODEL_NAME} (EN + TR)",
                            "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
                            "message": f"Training Epoch {epoch}/{epochs} — Step {global_step}/{total_steps}",
                            "epoch": epoch,
                            "total_epochs": epochs,
                            "global_step": global_step,
                            "total_steps": total_steps,
                            "progress_pct": round(100.0 * global_step / total_steps, 1),
                            "elapsed_sec": round(elapsed, 1),
                            "elapsed_str": _fmt_duration(elapsed),
                            "eta_sec": round(eta_sec, 1),
                            "eta_str": _fmt_duration(eta_sec),
                            "steps_per_sec": round(steps_per_sec, 2),
                            "current_loss": round(avg_w_loss, 4),
                            "lr": cur_lr,
                            "gpu_mem_mb": round(gpu_mb, 1),
                            "step_history": step_history[-150:],
                            "epoch_history": epoch_history,
                        }
                    )
                    window_loss = 0.0
                    window_batches = 0

        # End-of-epoch validation on BOTH English and Turkish
        _write_live_status(
            {
                "status": "evaluating",
                "model": f"Fine-Tuned {BASE_MODEL_NAME} (EN + TR)",
                "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
                "message": f"Validating Epoch {epoch}/{epochs} on EN + TR validation splits...",
                "epoch": epoch,
                "total_epochs": epochs,
                "global_step": global_step,
                "total_steps": total_steps,
                "progress_pct": round(100.0 * global_step / total_steps, 1),
                "elapsed_sec": round(time.time() - train_start, 1),
                "elapsed_str": _fmt_duration(time.time() - train_start),
                "eta_sec": round(((total_steps - global_step) / max(global_step / max(time.time() - train_start, 1e-6), 1e-6)), 1),
                "eta_str": _fmt_duration((total_steps - global_step) / max(global_step / max(time.time() - train_start, 1e-6), 1e-6)),
                "current_loss": step_history[-1]["loss"] if step_history else None,
                "lr": float(scheduler.get_last_lr()[0]),
                "gpu_mem_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if use_amp else 0.0,
                "step_history": step_history[-150:],
                "epoch_history": epoch_history,
            }
        )

        train_loss_ep = running_loss / len(y_train)
        en_val_m, _, _ = evaluate_loader(model, en_val_loader, criterion, device)
        tr_val_m, _, _ = evaluate_loader(model, tr_val_loader, criterion, device)
        combined_f1 = round((en_val_m["macro_f1"] + tr_val_m["macro_f1"]) / 2.0, 4)

        ep_record = {
            "epoch": epoch,
            "train_loss": round(train_loss_ep, 4),
            "en_val_f1": en_val_m["macro_f1"],
            "en_val_acc": en_val_m["accuracy"],
            "tr_val_f1": tr_val_m["macro_f1"],
            "tr_val_acc": tr_val_m["accuracy"],
            "combined_val_f1": combined_f1,
        }
        epoch_history.append(ep_record)
        print(
            f"Epoch {epoch}/{epochs} | Train Loss: {train_loss_ep:.4f} | "
            f"EN Val F1: {en_val_m['macro_f1']:.4f} | TR Val F1: {tr_val_m['macro_f1']:.4f} | "
            f"Avg F1: {combined_f1:.4f}"
        )

        if combined_f1 > best_combined_f1:
            best_combined_f1 = combined_f1
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

    # Final evaluation on all 4 test benchmarks
    best_model = AutoModelForSequenceClassification.from_pretrained(save_dir).to(device)
    en_test_m, _, _ = evaluate_loader(best_model, en_test_loader, criterion, device)
    tr_test_m, _, _ = evaluate_loader(best_model, tr_test_loader, criterion, device)
    yt_en_m, yt_en_preds, yt_en_true = evaluate_loader(best_model, yt_en_loader, criterion, device)
    yt_tr_m, yt_tr_preds, yt_tr_true = evaluate_loader(best_model, yt_tr_loader, criterion, device)

    print("\n=== Final Multilingual XLM-RoBERTa Results ===")
    print(f"  EN TweetEval Test (12,284): Acc={en_test_m['accuracy']:.4f}, Macro-F1={en_test_m['macro_f1']:.4f}")
    print(f"  TR Winvoker Test   (5,000): Acc={tr_test_m['accuracy']:.4f}, Macro-F1={tr_test_m['macro_f1']:.4f}")
    print(f"  EN YouTube Test       (90): Acc={yt_en_m['accuracy']:.4f}, Macro-F1={yt_en_m['macro_f1']:.4f}")
    print(f"  TR YouTube Test       (60): Acc={yt_tr_m['accuracy']:.4f}, Macro-F1={yt_tr_m['macro_f1']:.4f}")
    print("\n[TR YouTube Test Report]")
    print(classification_report(yt_tr_true, yt_tr_preds, target_names=LABEL_NAMES, digits=4))

    # Plot multilingual learning curves
    ep_nums = [h["epoch"] for h in epoch_history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot([s["step"] for s in step_history], [s["loss"] for s in step_history], color="#2563eb", linewidth=1.8)
    axes[0].set_title("Multilingual XLM-RoBERTa: Training Loss (Steps)")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")

    axes[1].plot(ep_nums, [h["en_val_f1"] for h in epoch_history], marker="o", label="EN Val Macro-F1")
    axes[1].plot(ep_nums, [h["tr_val_f1"] for h in epoch_history], marker="s", label="TR Val Macro-F1")
    axes[1].plot(ep_nums, [h["combined_val_f1"] for h in epoch_history], marker="^", linestyle="--", label="Combined Avg F1")
    axes[1].set_title("Multilingual XLM-RoBERTa: EN vs. TR Validation Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_xticks(ep_nums)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(EVAL_DIR / "multilingual_learning_curves.png", dpi=180)
    plt.close(fig)

    total_sec = round(time.time() - t0, 1)
    results = {
        "model": "Fine-Tuned XLM-RoBERTa (EN + TR)",
        "base_model": BASE_MODEL_NAME,
        "train_samples": len(combined_train),
        "epochs": epochs,
        "train_seconds": total_sec,
        "en_tweeteval_test": en_test_m,
        "tr_winvoker_test": tr_test_m,
        "en_youtube_test": yt_en_m,
        "tr_youtube_test": yt_tr_m,
        "epoch_history": epoch_history,
    }
    with (EVAL_DIR / "multilingual_results.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    _write_live_status(
        {
            "status": "completed",
            "model": f"Fine-Tuned {BASE_MODEL_NAME} (EN + TR)",
            "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
            "message": f"Training completed in {_fmt_duration(total_sec)}! EN YT F1: {yt_en_m['macro_f1']:.3f} | TR YT F1: {yt_tr_m['macro_f1']:.3f}",
            "epoch": epochs,
            "total_epochs": epochs,
            "global_step": total_steps,
            "total_steps": total_steps,
            "progress_pct": 100.0,
            "elapsed_sec": total_sec,
            "elapsed_str": _fmt_duration(total_sec),
            "eta_sec": 0.0,
            "eta_str": "00m 00s",
            "current_loss": step_history[-1]["loss"] if step_history else None,
            "lr": 0.0,
            "gpu_mem_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if use_amp else 0.0,
            "step_history": step_history[-150:],
            "epoch_history": epoch_history,
            "final_metrics": {
                "en_tweeteval_test": en_test_m,
                "tr_winvoker_test": tr_test_m,
                "en_youtube_test": yt_en_m,
                "tr_youtube_test": yt_tr_m,
            },
        }
    )
    print(f"Saved Fine-Tuned Multilingual XLM-RoBERTa -> {save_dir}")


if __name__ == "__main__":
    train_multilingual_xlmr()

"""Stage 2: Domain-Adaptive Fine-Tuning on 2025 Real YouTube Comments with Turkish Experience Replay."""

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
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.data_utils import EVAL_DIR, LABEL_NAMES, MODELS_DIR, preprocess_transformer
from training.train_multilingual import (
    LIVE_STATUS_PATH,
    TokenizedDataset,
    _fmt_duration,
    _write_live_status,
    evaluate_loader,
    load_turkish_sentiment_splits,
    set_seed,
)

SEED = 42
STAGE1_DIR = MODELS_DIR / "xlmr_multilingual_finetuned"
YT_LABEL_MAP = {"Negative": 0, "Neutral": 1, "Positive": 2}

# Exact 5 false-negative case studies discovered during live error analysis on 3Blue1Brown
ERROR_ANALYSIS_CASES = [
    ("This channel is so damn underrated", "positive"),
    ("why are you such a legend men !! these nutty crazy proffs dont know how to deal with when they are teaching shit", "positive"),
    ("This playlist is so goated that I had to re-watch to understand everything once again 😭", "positive"),
    ("why dont the teachers just tell me this stuff lmao, its like they don't want anyone to understand or pass", "positive"),
    ("im going to hunt down my math teachers for not explaining like this", "positive"),
]


def load_real_youtube_video_grouped_splits(
    train_n: int = 18000, val_n: int = 2000, test_n: int = 3000
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load real 2025 YouTube comments split by VideoID to prevent cross-video data leakage."""
    ds = load_dataset("AmaanP314/youtube-comment-sentiment", split="train")
    df = ds.to_pandas()[["VideoID", "CommentText", "Sentiment"]].dropna().copy()
    df["label"] = df["Sentiment"].map(YT_LABEL_MAP)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df = df.rename(columns={"CommentText": "text"})

    # Group split by unique VideoID so test videos are 100% unseen during training
    unique_vids = df["VideoID"].unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(unique_vids)

    n_vids = len(unique_vids)
    test_vids = set(unique_vids[: int(0.15 * n_vids)])
    val_vids = set(unique_vids[int(0.15 * n_vids) : int(0.25 * n_vids)])

    test_pool = df[df["VideoID"].isin(test_vids)]
    val_pool = df[df["VideoID"].isin(val_vids)]
    train_pool = df[~df["VideoID"].isin(test_vids | val_vids)]

    def _balanced_sample(pool: pd.DataFrame, total_n: int, boost_slang: bool = False) -> pd.DataFrame:
        per_cls = total_n // 3
        parts = []
        slang_re = r"\b(underrated|goated|goat|legend|lmao|lmfao|damn|insane|insanely|fire|peak|banger)\b|😭|😂"
        for cls in [0, 1, 2]:
            cls_df = pool[pool["label"] == cls]
            if boost_slang:
                slang_df = cls_df[cls_df["text"].str.contains(slang_re, case=False, regex=True, na=False)]
                take_slang = slang_df.sample(n=min(len(slang_df), per_cls // 3), random_state=SEED)
                rem_pool = cls_df.drop(index=take_slang.index)
                take_rem = rem_pool.sample(n=min(len(rem_pool), per_cls - len(take_slang)), random_state=SEED)
                parts.append(pd.concat([take_slang, take_rem], ignore_index=True))
            else:
                parts.append(cls_df.sample(n=min(len(cls_df), per_cls), random_state=SEED))
        return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    yt_train = _balanced_sample(train_pool, train_n, boost_slang=True)
    yt_val = _balanced_sample(val_pool, val_n, boost_slang=False)
    yt_test = _balanced_sample(test_pool, test_n, boost_slang=False)
    return yt_train, yt_val, yt_test


@torch.no_grad()
def predict_case_studies(model, tokenizer, device: str) -> list[dict]:
    model.eval()
    texts = [preprocess_transformer(t) for t, _ in ERROR_ANALYSIS_CASES]
    enc = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()

    rows = []
    for (raw_text, expected), row in zip(ERROR_ANALYSIS_CASES, probs):
        pred_idx = int(np.argmax(row))
        score = float(row[2] - row[0])
        rows.append(
            {
                "text": raw_text,
                "expected": expected,
                "predicted": LABEL_NAMES[pred_idx],
                "score": round(score, 3),
                "correct": LABEL_NAMES[pred_idx] == expected,
            }
        )
    return rows


def run_stage2_domain_adaptation() -> None:
    set_seed(SEED)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    _write_live_status(
        {
            "status": "initializing",
            "model": "Stage 2: XLM-RoBERTa Real YouTube Domain Adaptation (EN + TR)",
            "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
            "message": "Loading 1M+ Real 2025 YouTube dataset (video-grouped split) & Turkish replay buffer...",
            "epoch": 0,
            "total_epochs": 2,
            "global_step": 0,
            "total_steps": 1,
            "progress_pct": 0.0,
            "elapsed_sec": 0.0,
            "elapsed_str": "00m 00s",
            "eta_sec": None,
            "eta_str": "Calculating...",
            "current_loss": None,
            "lr": 1e-5,
            "gpu_mem_mb": 0.0,
            "step_history": [],
            "epoch_history": [],
        }
    )

    print("=== Stage 2: Real 2025 YouTube Domain-Adaptive Fine-Tuning (Video-Grouped Split) ===")
    yt_train, yt_val, yt_test = load_real_youtube_video_grouped_splits(
        train_n=18000, val_n=2000, test_n=3000
    )
    tr_replay, tr_val, tr_test = load_turkish_sentiment_splits(
        train_size=6000, val_size=2000, test_size=5000
    )

    combined_train = pd.concat(
        [yt_train[["text", "label"]], tr_replay[["text", "label"]]], ignore_index=True
    ).sample(frac=1.0, random_state=SEED)

    print(
        f"Stage 2 Train: {len(combined_train):,} ({len(yt_train):,} Real 2025 YouTube + {len(tr_replay):,} TR Replay) | "
        f"Unseen Real YouTube Test: {len(yt_test):,} | TR Test: {len(tr_test):,}"
    )

    tokenizer = AutoTokenizer.from_pretrained(STAGE1_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(STAGE1_DIR).to(device)
    criterion = nn.CrossEntropyLoss()

    train_ds = TokenizedDataset([preprocess_transformer(t) for t in combined_train["text"]], combined_train["label"].tolist(), tokenizer, max_length=112)
    yt_val_ds = TokenizedDataset([preprocess_transformer(t) for t in yt_val["text"]], yt_val["label"].tolist(), tokenizer, max_length=112)
    yt_test_ds = TokenizedDataset([preprocess_transformer(t) for t in yt_test["text"]], yt_test["label"].tolist(), tokenizer, max_length=112)
    tr_val_ds = TokenizedDataset([preprocess_transformer(t) for t in tr_val["text"]], tr_val["label"].tolist(), tokenizer, max_length=112)
    tr_test_ds = TokenizedDataset([preprocess_transformer(t) for t in tr_test["text"]], tr_test["label"].tolist(), tokenizer, max_length=112)

    batch_size = 32
    grad_accum = 2
    epochs = 2

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    yt_val_loader = DataLoader(yt_val_ds, batch_size=128)
    yt_test_loader = DataLoader(yt_test_ds, batch_size=128)
    tr_val_loader = DataLoader(tr_val_ds, batch_size=128)
    tr_test_loader = DataLoader(tr_test_ds, batch_size=128)

    # BEFORE Stage 2 baseline evaluation
    print("\n--- Evaluating Stage 1 (BEFORE YouTube Domain Adaptation) ---")
    before_yt_test, _, _ = evaluate_loader(model, yt_test_loader, criterion, device)
    before_tr_test, _, _ = evaluate_loader(model, tr_test_loader, criterion, device)
    before_cases = predict_case_studies(model, tokenizer, device)
    print(f"  [BEFORE] Real 2025 YouTube Test (3,000): Acc={before_yt_test['accuracy']:.4f}, Macro-F1={before_yt_test['macro_f1']:.4f}")
    print(f"  [BEFORE] TR Winvoker Test       (5,000): Acc={before_tr_test['accuracy']:.4f}, Macro-F1={before_tr_test['macro_f1']:.4f}")
    print(f"  [BEFORE] 3Blue1Brown Error Cases Correct: {sum(c['correct'] for c in before_cases)}/{len(before_cases)}")

    steps_per_epoch = (len(train_loader) + grad_accum - 1) // grad_accum
    total_steps = steps_per_epoch * epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_avg_val = -1.0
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
            desc=f"Stage2 Epoch {epoch}/{epochs}",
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
                    sps = global_step / max(elapsed, 1e-6)
                    eta_sec = max(0, total_steps - global_step) / max(sps, 1e-6)
                    avg_w_loss = window_loss / max(window_batches, 1)
                    gpu_mb = torch.cuda.memory_allocated() / (1024 * 1024) if use_amp else 0.0
                    cur_lr = float(scheduler.get_last_lr()[0])

                    step_history.append({"step": global_step, "loss": round(avg_w_loss, 4)})
                    pbar.set_postfix(loss=f"{avg_w_loss:.4f}", eta=_fmt_duration(eta_sec))
                    _write_live_status(
                        {
                            "status": "running",
                            "model": "Stage 2: XLM-RoBERTa Real YouTube Domain Adaptation (EN + TR)",
                            "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
                            "message": f"Domain Adaptation Epoch {epoch}/{epochs} — Step {global_step}/{total_steps}",
                            "epoch": epoch,
                            "total_epochs": epochs,
                            "global_step": global_step,
                            "total_steps": total_steps,
                            "progress_pct": round(100.0 * global_step / total_steps, 1),
                            "elapsed_sec": round(elapsed, 1),
                            "elapsed_str": _fmt_duration(elapsed),
                            "eta_sec": round(eta_sec, 1),
                            "eta_str": _fmt_duration(eta_sec),
                            "current_loss": round(avg_w_loss, 4),
                            "lr": cur_lr,
                            "gpu_mem_mb": round(gpu_mb, 1),
                            "step_history": step_history[-150:],
                            "epoch_history": epoch_history,
                        }
                    )
                    window_loss = 0.0
                    window_batches = 0

        # End-of-epoch validation
        yt_val_m, _, _ = evaluate_loader(model, yt_val_loader, criterion, device)
        tr_val_m, _, _ = evaluate_loader(model, tr_val_loader, criterion, device)
        avg_f1 = round((yt_val_m["macro_f1"] + tr_val_m["macro_f1"]) / 2.0, 4)

        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / len(combined_train), 4),
                "real_yt_val_f1": yt_val_m["macro_f1"],
                "tr_val_f1": tr_val_m["macro_f1"],
                "combined_val_f1": avg_f1,
            }
        )
        print(
            f"Epoch {epoch}/{epochs} | Real YouTube Val F1: {yt_val_m['macro_f1']:.4f} | "
            f"TR Val F1: {tr_val_m['macro_f1']:.4f} | Avg: {avg_f1:.4f}"
        )

        if avg_f1 > best_avg_val:
            best_avg_val = avg_f1
            model.save_pretrained(STAGE1_DIR)
            tokenizer.save_pretrained(STAGE1_DIR)

    # AFTER Stage 2 evaluation
    best_model = AutoModelForSequenceClassification.from_pretrained(STAGE1_DIR).to(device)
    after_yt_test, yt_preds, yt_true = evaluate_loader(best_model, yt_test_loader, criterion, device)
    after_tr_test, _, _ = evaluate_loader(best_model, tr_test_loader, criterion, device)
    after_cases = predict_case_studies(best_model, tokenizer, device)

    print("\n=== Stage 2 Complete: BEFORE vs. AFTER YouTube Domain Adaptation ===")
    print(f"  Real 2025 YouTube Test (3,000): {before_yt_test['macro_f1']:.4f} -> {after_yt_test['macro_f1']:.4f} ({after_yt_test['macro_f1'] - before_yt_test['macro_f1']:+.4f})")
    print(f"  TR Winvoker Test       (5,000): {before_tr_test['macro_f1']:.4f} -> {after_tr_test['macro_f1']:.4f} ({after_tr_test['macro_f1'] - before_tr_test['macro_f1']:+.4f})")
    print(f"  3Blue1Brown Slang/Humor Cases : {sum(c['correct'] for c in before_cases)}/5 -> {sum(c['correct'] for c in after_cases)}/5")
    for b, a in zip(before_cases, after_cases):
        print(f"    \"{b['text'][:55]}...\" | Before: {b['predicted']} ({b['score']:+.2f}) -> After: {a['predicted']} ({a['score']:+.2f})")

    print("\n[AFTER — Real 2025 YouTube Test Classification Report (N=3,000)]")
    print(classification_report(yt_true, yt_preds, target_names=LABEL_NAMES, digits=4))

    # Plot Before vs After chart
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    labels = ["Real 2025 YouTube Test\n(N=3,000 Unseen Videos)", "Turkish Winvoker Test\n(N=5,000 Retention)"]
    x = np.arange(len(labels))
    w = 0.32
    b_vals = [before_yt_test["macro_f1"], before_tr_test["macro_f1"]]
    a_vals = [after_yt_test["macro_f1"], after_tr_test["macro_f1"]]
    bars1 = ax.bar(x - w / 2, b_vals, w, label="Stage 1 (TweetEval + Winvoker)", color="#94a3b8")
    bars2 = ax.bar(x + w / 2, a_vals, w, label="Stage 2 (+Real 2025 YouTube Adaptation)", color="#16a34a")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1-Score")
    ax.set_title("Domain-Adaptive Fine-Tuning Impact (Before vs. After)")
    ax.legend()
    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "domain_adaptation_comparison.png", dpi=180)
    plt.close(fig)

    total_sec = round(time.time() - t0, 1)
    report = {
        "dataset": "AmaanP314/youtube-comment-sentiment (1M+ 2025 YouTube comments, VideoID-grouped split)",
        "stage2_train_samples": len(combined_train),
        "train_seconds": total_sec,
        "before_stage1": {
            "real_youtube_test_3000": before_yt_test,
            "tr_winvoker_test_5000": before_tr_test,
            "error_cases_correct": f"{sum(c['correct'] for c in before_cases)}/{len(before_cases)}",
            "case_studies": before_cases,
        },
        "after_stage2": {
            "real_youtube_test_3000": after_yt_test,
            "tr_winvoker_test_5000": after_tr_test,
            "error_cases_correct": f"{sum(c['correct'] for c in after_cases)}/{len(after_cases)}",
            "case_studies": after_cases,
        },
        "epoch_history": epoch_history,
    }
    with (EVAL_DIR / "domain_adaptation_results.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    _write_live_status(
        {
            "status": "completed",
            "model": "Stage 2: XLM-RoBERTa Real YouTube Domain Adaptation (EN + TR)",
            "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
            "message": (
                f"Done in {_fmt_duration(total_sec)}! Real 2025 YouTube F1: "
                f"{before_yt_test['macro_f1']:.3f} -> {after_yt_test['macro_f1']:.3f} | "
                f"TR F1: {after_tr_test['macro_f1']:.3f}"
            ),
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
        }
    )
    print(f"\nSaved Domain Adaptation results -> {EVAL_DIR / 'domain_adaptation_results.json'}")


if __name__ == "__main__":
    run_stage2_domain_adaptation()

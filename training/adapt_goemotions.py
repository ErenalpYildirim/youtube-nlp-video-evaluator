"""Stage 2B: Clean Human-Labeled Informal Slang Adaptation using Google Research GoEmotions (ACL 2020)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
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

from training.data_utils import (
    EVAL_DIR,
    LABEL_NAMES,
    MODELS_DIR,
    load_tweet_eval_sentiment,
    preprocess_transformer,
)
from training.train_multilingual import (
    TokenizedDataset,
    _fmt_duration,
    _write_live_status,
    evaluate_loader,
    load_turkish_sentiment_splits,
    set_seed,
)

SEED = 42
MODEL_DIR = MODELS_DIR / "xlmr_multilingual_finetuned"
STAGE1_BACKUP_ZIP = PROJECT_ROOT.parent / "youtube_nlp_models.zip"

# Official ACL 2020 GoEmotions (Demszky et al., Google Research) 3-class sentiment grouping
POS_EMOTIONS = {
    "admiration", "amusement", "approval", "caring", "desire",
    "excitement", "gratitude", "joy", "love", "optimism", "pride", "relief",
}
NEG_EMOTIONS = {
    "anger", "annoyance", "disappointment", "disapproval", "disgust",
    "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness",
}
NEU_EMOTIONS = {"neutral", "realization", "surprise", "curiosity", "confusion"}

AUDIT_COMMENTS = [
    ("Why are these videos SO good??!", "positive"),
    ("These videos are absolutely incredible—you're spoiling us!", "positive"),
    ("This channel is so damn underrated", "positive"),
    ("You and Socratica are carrying tertiary maths education on your backs", "positive"),
    ("This playlist is so goated that I had to re-watch to understand everything once again 😭", "positive"),
    ("it's a crime how I passed linear algebra without watching this. Where were you 3 years ago!", "positive"),
    ("The audio is way too quiet and blurry, impossible to follow.", "negative"),
    ("What software did you use to render these animations?", "neutral"),
]


def restore_clean_stage1_from_zip() -> None:
    """Restore the clean Stage 1 (TweetEval + Winvoker) checkpoint before running Stage 2B."""
    if not STAGE1_BACKUP_ZIP.exists():
        raise FileNotFoundError(f"Clean Stage 1 backup ZIP not found at {STAGE1_BACKUP_ZIP}")
    print(f"Restoring clean Stage 1 weights from {STAGE1_BACKUP_ZIP} ...")
    with zipfile.ZipFile(STAGE1_BACKUP_ZIP, "r") as zf:
        members = [m for m in zf.namelist() if m.startswith("models/xlmr_multilingual_finetuned/")]
        for member in members:
            zf.extract(member, PROJECT_ROOT)
    print(f"Restored {len(members)} clean Stage 1 files into {MODEL_DIR}")


def load_goemotions_3class() -> dict[str, pd.DataFrame]:
    """Load GoEmotions (ACL 2020) and map human consensus emotions to 3 clean sentiment classes."""
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    emo_names = ds["train"].features["labels"].feature.names

    splits: dict[str, pd.DataFrame] = {}
    for split_name in ["train", "validation", "test"]:
        rows = []
        for item in ds[split_name]:
            text = str(item["text"] or "").strip()
            # Exclude Reddit anonymized placeholder comments to avoid domain artifact tokens
            if "[NAME]" in text or "[RELIGION]" in text or len(text) < 4:
                continue
            emos = {emo_names[idx] for idx in item["labels"]}
            has_pos = bool(emos & POS_EMOTIONS)
            has_neg = bool(emos & NEG_EMOTIONS)
            has_neu = bool(emos & NEU_EMOTIONS)

            # Strict single-polarity consensus filter (drop ambiguous mixed pos+neg comments)
            if has_pos and not has_neg:
                label = 2
            elif has_neg and not has_pos:
                label = 0
            elif has_neu and not has_pos and not has_neg:
                label = 1
            else:
                continue

            rows.append({"text": text, "label": label})

        splits[split_name] = pd.DataFrame(rows)
    return splits


@torch.no_grad()
def audit_3blue1brown_video(model, tokenizer, device: str) -> dict:
    """Evaluate model directly on the 497 real 3Blue1Brown Linear Algebra comments (k7RM-ot2NWY)."""
    raw_json = subprocess.check_output(
        ["git", "show", "HEAD~1:cache/k7RM-ot2NWY_finetuned_xlmr_multilingual.json"],
        cwd=PROJECT_ROOT,
    ).decode("utf-8")
    data = json.loads(raw_json)
    comments = data["comments"]
    texts = [preprocess_transformer(c["text"]) for c in comments]

    model.eval()
    preds_all = []
    use_amp = device == "cuda"
    for i in range(0, len(texts), 64):
        enc = tokenizer(texts[i : i + 64], padding=True, truncation=True, max_length=128, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
        preds_all.extend(probs.argmax(axis=-1).tolist())

    n = len(preds_all)
    neg_n = sum(1 for p in preds_all if p == 0)
    neu_n = sum(1 for p in preds_all if p == 1)
    pos_n = sum(1 for p in preds_all if p == 2)

    # Also check our 8 audit cases
    audit_texts = [preprocess_transformer(t) for t, _ in AUDIT_COMMENTS]
    enc = tokenizer(audit_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
    case_rows = []
    for (raw_t, exp), row in zip(AUDIT_COMMENTS, probs):
        pred_lbl = LABEL_NAMES[int(np.argmax(row))]
        case_rows.append(
            {
                "text": raw_t,
                "expected": exp,
                "predicted": pred_lbl,
                "score": round(float(row[2] - row[0]), 3),
                "correct": pred_lbl == exp,
            }
        )

    return {
        "total_comments": n,
        "positive_pct": round(100.0 * pos_n / n, 1),
        "neutral_pct": round(100.0 * neu_n / n, 1),
        "negative_pct": round(100.0 * neg_n / n, 1),
        "negative_count": neg_n,
        "audit_correct": f"{sum(r['correct'] for r in case_rows)}/{len(case_rows)}",
        "audit_cases": case_rows,
    }


def run_stage2b_goemotions() -> None:
    set_seed(SEED)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    _write_live_status(
        {
            "status": "initializing",
            "model": "Stage 2B: XLM-RoBERTa + Human-Labeled GoEmotions (ACL 2020)",
            "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
            "message": "Restoring clean Stage 1 checkpoint & loading human-annotated GoEmotions dataset...",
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

    restore_clean_stage1_from_zip()

    print("=== Stage 2B: Human-Labeled GoEmotions Informal Slang Adaptation ===")
    ge_splits = load_goemotions_3class()
    en_splits = load_tweet_eval_sentiment()
    tr_replay, tr_val, tr_test = load_turkish_sentiment_splits(train_size=6000, val_size=2000, test_size=5000)

    # Preserve GoEmotions natural human distribution (no artificial Negative inflation!)
    ge_train_n = min(18000, len(ge_splits["train"]))
    ge_train, _ = train_test_split(
        ge_splits["train"], train_size=ge_train_n, stratify=ge_splits["train"]["label"], random_state=SEED
    )
    en_replay, _ = train_test_split(
        en_splits["train"], train_size=4000, stratify=en_splits["train"]["label"], random_state=SEED
    )

    combined_train = pd.concat(
        [ge_train[["text", "label"]], tr_replay[["text", "label"]], en_replay[["text", "label"]]],
        ignore_index=True,
    ).sample(frac=1.0, random_state=SEED)

    print("GoEmotions Train Natural Dist:", ge_train["label"].value_counts().sort_index().to_dict())
    print(
        f"Stage 2B Train: {len(combined_train):,} ({len(ge_train):,} GoEmotions + {len(tr_replay):,} TR + {len(en_replay):,} TweetEval) | "
        f"GoEmotions Test: {len(ge_splits['test']):,} | TR Test: {len(tr_test):,}"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    criterion = nn.CrossEntropyLoss()

    train_ds = TokenizedDataset([preprocess_transformer(t) for t in combined_train["text"]], combined_train["label"].tolist(), tokenizer, max_length=112)
    ge_val_ds = TokenizedDataset([preprocess_transformer(t) for t in ge_splits["validation"]["text"]], ge_splits["validation"]["label"].tolist(), tokenizer, max_length=112)
    ge_test_ds = TokenizedDataset([preprocess_transformer(t) for t in ge_splits["test"]["text"]], ge_splits["test"]["label"].tolist(), tokenizer, max_length=112)
    tr_val_ds = TokenizedDataset([preprocess_transformer(t) for t in tr_val["text"]], tr_val["label"].tolist(), tokenizer, max_length=112)
    tr_test_ds = TokenizedDataset([preprocess_transformer(t) for t in tr_test["text"]], tr_test["label"].tolist(), tokenizer, max_length=112)
    en_test_ds = TokenizedDataset([preprocess_transformer(t) for t in en_splits["test"]["text"]], en_splits["test"]["label"].tolist(), tokenizer, max_length=112)

    batch_size = 32
    grad_accum = 2
    epochs = 2

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    ge_val_loader = DataLoader(ge_val_ds, batch_size=128)
    ge_test_loader = DataLoader(ge_test_ds, batch_size=128)
    tr_val_loader = DataLoader(tr_val_ds, batch_size=128)
    tr_test_loader = DataLoader(tr_test_ds, batch_size=128)
    en_test_loader = DataLoader(en_test_ds, batch_size=128)

    # Evaluate clean Stage 1 BEFORE GoEmotions
    print("\n--- Evaluating Clean Stage 1 (BEFORE GoEmotions) ---")
    s1_ge_test, _, _ = evaluate_loader(model, ge_test_loader, criterion, device)
    s1_tr_test, _, _ = evaluate_loader(model, tr_test_loader, criterion, device)
    s1_en_test, _, _ = evaluate_loader(model, en_test_loader, criterion, device)
    s1_3b1b = audit_3blue1brown_video(model, tokenizer, device)
    print(f"  [Stage 1] GoEmotions Test F1: {s1_ge_test['macro_f1']:.4f} | TweetEval F1: {s1_en_test['macro_f1']:.4f} | TR F1: {s1_tr_test['macro_f1']:.4f}")
    print(f"  [Stage 1] 3Blue1Brown Neg: {s1_3b1b['negative_count']}/497 ({s1_3b1b['negative_pct']}%) | Audit: {s1_3b1b['audit_correct']}")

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

        pbar = tqdm(enumerate(train_loader, start=1), total=len(train_loader), desc=f"Stage2B Epoch {epoch}/{epochs}", dynamic_ncols=True)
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

                    step_history.append({"step": global_step, "loss": round(avg_w_loss, 4)})
                    pbar.set_postfix(loss=f"{avg_w_loss:.4f}", eta=_fmt_duration(eta_sec))
                    _write_live_status(
                        {
                            "status": "running",
                            "model": "Stage 2B: XLM-RoBERTa + Human-Labeled GoEmotions (ACL 2020)",
                            "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
                            "message": f"Human-Labeled GoEmotions Adaptation Epoch {epoch}/{epochs} — Step {global_step}/{total_steps}",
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
                            "lr": float(scheduler.get_last_lr()[0]),
                            "gpu_mem_mb": round(gpu_mb, 1),
                            "step_history": step_history[-150:],
                            "epoch_history": epoch_history,
                        }
                    )
                    window_loss = 0.0
                    window_batches = 0

        ge_val_m, _, _ = evaluate_loader(model, ge_val_loader, criterion, device)
        tr_val_m, _, _ = evaluate_loader(model, tr_val_loader, criterion, device)
        avg_f1 = round((ge_val_m["macro_f1"] + tr_val_m["macro_f1"]) / 2.0, 4)

        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_loss / len(combined_train), 4),
                "goemotions_val_f1": ge_val_m["macro_f1"],
                "tr_val_f1": tr_val_m["macro_f1"],
                "combined_val_f1": avg_f1,
            }
        )
        print(f"Epoch {epoch}/{epochs} | GoEmotions Val F1: {ge_val_m['macro_f1']:.4f} | TR Val F1: {tr_val_m['macro_f1']:.4f} | Avg: {avg_f1:.4f}")

        if avg_f1 > best_avg_val:
            best_avg_val = avg_f1
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

    # Evaluate AFTER Stage 2B
    best_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    s2b_ge_test, ge_preds, ge_true = evaluate_loader(best_model, ge_test_loader, criterion, device)
    s2b_tr_test, _, _ = evaluate_loader(best_model, tr_test_loader, criterion, device)
    s2b_en_test, _, _ = evaluate_loader(best_model, en_test_loader, criterion, device)
    s2b_3b1b = audit_3blue1brown_video(best_model, tokenizer, device)

    print("\n=== Stage 2B Complete: Clean Stage 1 vs. Stage 2B (Human GoEmotions) ===")
    print(f"  GoEmotions Human Test ({len(ge_true):,}): {s1_ge_test['macro_f1']:.4f} -> {s2b_ge_test['macro_f1']:.4f} ({s2b_ge_test['macro_f1'] - s1_ge_test['macro_f1']:+.4f})")
    print(f"  EN TweetEval Test    (12,284): {s1_en_test['macro_f1']:.4f} -> {s2b_en_test['macro_f1']:.4f} ({s2b_en_test['macro_f1'] - s1_en_test['macro_f1']:+.4f})")
    print(f"  TR Winvoker Test      (5,000): {s1_tr_test['macro_f1']:.4f} -> {s2b_tr_test['macro_f1']:.4f} ({s2b_tr_test['macro_f1'] - s1_tr_test['macro_f1']:+.4f})")
    print(f"  3Blue1Brown False Negs (/497): Stage 1={s1_3b1b['negative_count']} ({s1_3b1b['negative_pct']}%) | Stage 2A(Auto-Noisy)=27 (5.4%) | Stage 2B(Human GoEmotions)={s2b_3b1b['negative_count']} ({s2b_3b1b['negative_pct']}%)")
    print(f"  Audit Cases Correct          : Stage 1={s1_3b1b['audit_correct']} -> Stage 2B={s2b_3b1b['audit_correct']}")
    for r in s2b_3b1b["audit_cases"]:
        mark = "OK" if r["correct"] else "MISS"
        print(f"    [{mark}] {r['predicted']:8s} ({r['score']:+.2f}) | {r['text'][:75]}")

    print("\n[AFTER — GoEmotions Human Test Classification Report]")
    print(classification_report(ge_true, ge_preds, target_names=LABEL_NAMES, digits=4))

    # Plot 3-way Comparison Chart
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    benchmarks = ["GoEmotions Human\n(Informal Slang)", "TweetEval EN\n(In-Domain)", "Winvoker TR\n(Retention)"]
    x = np.arange(len(benchmarks))
    w = 0.34
    s1_vals = [s1_ge_test["macro_f1"], s1_en_test["macro_f1"], s1_tr_test["macro_f1"]]
    s2b_vals = [s2b_ge_test["macro_f1"], s2b_en_test["macro_f1"], s2b_tr_test["macro_f1"]]
    b1 = axes[0].bar(x - w / 2, s1_vals, w, label="Stage 1 (TweetEval + TR)", color="#94a3b8")
    b2 = axes[0].bar(x + w / 2, s2b_vals, w, label="Stage 2B (+Human GoEmotions)", color="#16a34a")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(benchmarks)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Macro F1-Score")
    axes[0].set_title("Human-Labeled GoEmotions Adaptation (Before vs. After)")
    axes[0].legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Right subplot: False Negative Audit on 3Blue1Brown (497 comments)
    stages = ["Stage 1\n(Baseline)", "Stage 2A\n(Auto-Labeled 1M\nNoisy)", "Stage 2B\n(Human-Labeled\nGoEmotions)"]
    neg_counts = [s1_3b1b["negative_count"], 27, s2b_3b1b["negative_count"]]
    colors = ["#64748b", "#ef4444", "#16a34a"]
    bars_r = axes[1].bar(stages, neg_counts, color=colors, width=0.52)
    axes[1].set_ylabel("Predicted Negative Count (out of 497)")
    axes[1].set_title("Data Quality Audit: False Negatives on 3Blue1Brown")
    axes[1].set_ylim(0, max(neg_counts) + 8)
    for bar, val in zip(bars_r, neg_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val} ({100*val/497:.1f}%)", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(EVAL_DIR / "goemotions_adaptation_comparison.png", dpi=180)
    plt.close(fig)

    total_sec = round(time.time() - t0, 1)
    report = {
        "dataset": "google-research-datasets/go_emotions (ACL 2020, 100% human-annotated Reddit comments)",
        "stage2b_train_samples": len(combined_train),
        "train_seconds": total_sec,
        "stage1_clean": {
            "goemotions_test": s1_ge_test,
            "tweeteval_test": s1_en_test,
            "tr_winvoker_test": s1_tr_test,
            "audit_3blue1brown": s1_3b1b,
        },
        "stage2b_human_goemotions": {
            "goemotions_test": s2b_ge_test,
            "tweeteval_test": s2b_en_test,
            "tr_winvoker_test": s2b_tr_test,
            "audit_3blue1brown": s2b_3b1b,
        },
        "epoch_history": epoch_history,
    }
    with (EVAL_DIR / "goemotions_adaptation_results.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    _write_live_status(
        {
            "status": "completed",
            "model": "Stage 2B: XLM-RoBERTa + Human-Labeled GoEmotions (ACL 2020)",
            "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
            "message": (
                f"Done in {_fmt_duration(total_sec)}! GoEmotions F1: {s1_ge_test['macro_f1']:.3f} -> {s2b_ge_test['macro_f1']:.3f} | "
                f"3Blue1Brown Neg: 27 -> {s2b_3b1b['negative_count']} | TR F1: {s2b_tr_test['macro_f1']:.3f}"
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
    print(f"Saved Stage 2B GoEmotions results -> {EVAL_DIR / 'goemotions_adaptation_results.json'}")


if __name__ == "__main__":
    run_stage2b_goemotions()

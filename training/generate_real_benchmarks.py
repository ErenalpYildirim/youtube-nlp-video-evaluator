"""Recompute Confusion Matrices, Model Comparison Chart, Dataset EDA, and INT8 Quantization on 100% REAL human-labeled benchmarks (zero synthetic data)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.adapt_goemotions import load_goemotions_3class
from training.data_utils import (
    EVAL_DIR,
    LABEL_NAMES,
    MODELS_DIR,
    load_tweet_eval_sentiment,
    preprocess_cleaned,
    preprocess_transformer,
)
from training.train_bilstm import BiLSTMAttentionClassifier, encode_text

SEED = 42


@torch.no_grad()
def _predict_hf(model, tokenizer, texts: list[str], device: str, batch_size: int = 64) -> tuple[list[int], float]:
    model.eval()
    t0 = time.perf_counter()
    preds: list[int] = []
    use_amp = device == "cuda"
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], padding=True, truncation=True, max_length=96, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(**enc).logits
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
    elapsed = time.perf_counter() - t0
    return preds, elapsed


def main() -> None:
    print("=== Loading 100% Real Human-Annotated Benchmarks ===")
    te_splits = load_tweet_eval_sentiment()
    ge_splits = load_goemotions_3class()

    test_df = te_splits["test"]
    y_test = test_df["label"].tolist()
    texts_clean = [preprocess_cleaned(t, demojize=True) for t in test_df["text"]]
    texts_tr = [preprocess_transformer(t) for t in test_df["text"]]

    # 1. Real Dataset Distribution Plot (TweetEval + GoEmotions Human 3-Class — zero synthetic!)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    te_counts = {
        name.capitalize(): df["label"].value_counts().reindex([0, 1, 2], fill_value=0).values
        for name, df in te_splits.items()
    }
    pd.DataFrame(te_counts, index=["Negative", "Neutral", "Positive"]).plot(
        kind="bar", ax=axes[0], color=["#2563eb", "#f59e0b", "#10b981"]
    )
    axes[0].set_title("TweetEval Sentiment\n(Human-Annotated EN)", fontsize=11)
    axes[0].set_ylabel("Number of Samples")
    axes[0].tick_params(axis="x", rotation=0)

    ge_counts = {
        name.capitalize(): df["label"].value_counts().reindex([0, 1, 2], fill_value=0).values
        for name, df in ge_splits.items()
    }
    pd.DataFrame(ge_counts, index=["Negative", "Neutral", "Positive"]).plot(
        kind="bar", ax=axes[1], color=["#7c3aed", "#ec4899", "#14b8a6"]
    )
    axes[1].set_title("GoEmotions 3-Class Consensus\n(Human-Annotated Reddit)", fontsize=11)
    axes[1].set_ylabel("Number of Samples")
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(EVAL_DIR / "dataset_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Updated eval/dataset_distribution.png (100% real datasets)")

    # 2. Real Confusion Matrices on ALL 12,284 TweetEval Test Comments!
    print("Computing predictions on full TweetEval Test (N=12,284)...")
    lr_model = joblib.load(MODELS_DIR / "classical_tfidf_logreg.joblib")
    lr_preds = lr_model.predict(texts_clean).tolist()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(MODELS_DIR / "bilstm_attention.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    bilstm = BiLSTMAttentionClassifier(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        num_classes=cfg["num_classes"],
        dropout=cfg["dropout"],
    ).to(device)
    bilstm.load_state_dict(ckpt["state_dict"])
    bilstm.eval()
    bilstm_preds: list[int] = []
    with torch.no_grad():
        for i in range(0, len(texts_clean), 256):
            batch_ids = torch.tensor(
                [encode_text(t, ckpt["vocab"], cfg["max_len"]) for t in texts_clean[i : i + 256]],
                dtype=torch.long,
                device=device,
            )
            bilstm_preds.extend(bilstm(batch_ids).argmax(dim=-1).cpu().tolist())

    model_dir = MODELS_DIR / "distilroberta_finetuned"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    gpu_model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    tr_preds, _ = _predict_hf(gpu_model, tokenizer, texts_tr, device=device, batch_size=128)
    del gpu_model
    if device == "cuda":
        torch.cuda.empty_cache()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    panels = [
        ("Tuned TF-IDF + LogReg", lr_preds, "Blues"),
        ("Custom BiLSTM + Attention", bilstm_preds, "Purples"),
        ("Fine-Tuned DistilRoBERTa", tr_preds, "Greens"),
    ]
    for ax, (title, preds, cmap) in zip(axes, panels):
        cm = confusion_matrix(y_test, preds, labels=[0, 1, 2])
        f1 = f1_score(y_test, preds, average="macro")
        ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES).plot(ax=ax, cmap=cmap, colorbar=False, values_format="d")
        ax.set_title(f"{title}\nTweetEval Test Macro-F1: {f1:.4f}")
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "confusion_matrices.png", dpi=180)
    plt.close(fig)
    print("Updated eval/confusion_matrices.png (full 12,284 real TweetEval Test)")

    # 3. Real INT8 Dynamic Quantization Benchmark on 500 Stratified Real TweetEval Test Comments (CPU)
    print("Running FP32 vs INT8 CPU benchmark on 500 real TweetEval Test comments...")
    sub_texts, _, sub_y, _ = train_test_split(
        texts_tr, y_test, train_size=500, stratify=y_test, random_state=SEED
    )
    fp32_cpu = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cpu").eval()
    fp32_size_mb = sum(p.numel() * p.element_size() for p in fp32_cpu.parameters()) / (1024 * 1024)
    fp32_preds, fp32_sec = _predict_hf(fp32_cpu, tokenizer, sub_texts, device="cpu", batch_size=32)

    int8_cpu = torch.ao.quantization.quantize_dynamic(fp32_cpu, {nn.Linear}, dtype=torch.qint8)
    int8_path = MODELS_DIR / "distilroberta_int8.pt"
    torch.save(int8_cpu.state_dict(), int8_path)
    int8_size_mb = int8_path.stat().st_size / (1024 * 1024)
    int8_preds, int8_sec = _predict_hf(int8_cpu, tokenizer, sub_texts, device="cpu", batch_size=32)

    quant_report = {
        "benchmark_dataset": "TweetEval Test stratified real subset (N=500)",
        "fp32": {
            "accuracy": round(float(accuracy_score(sub_y, fp32_preds)), 4),
            "macro_f1": round(float(f1_score(sub_y, fp32_preds, average="macro")), 4),
            "cpu_total_sec": round(fp32_sec, 3),
            "ms_per_comment": round(1000.0 * fp32_sec / len(sub_texts), 2),
            "size_mb": round(fp32_size_mb, 1),
        },
        "int8_dynamic": {
            "accuracy": round(float(accuracy_score(sub_y, int8_preds)), 4),
            "macro_f1": round(float(f1_score(sub_y, int8_preds, average="macro")), 4),
            "cpu_total_sec": round(int8_sec, 3),
            "ms_per_comment": round(1000.0 * int8_sec / len(sub_texts), 2),
            "size_mb": round(int8_size_mb, 1),
            "speedup_x": round(fp32_sec / max(int8_sec, 1e-6), 2),
            "size_reduction_pct": round(100.0 * (1.0 - int8_size_mb / fp32_size_mb), 1),
        },
    }
    with (EVAL_DIR / "quantization_benchmark.json").open("w", encoding="utf-8") as fh:
        json.dump(quant_report, fh, indent=2)
    print("REAL INT8 Benchmark:", json.dumps(quant_report, indent=2))

    # 4. Real Model Comparison Chart (TweetEval Test N=12,284: Accuracy & Macro-F1 — ZERO synthetic!)
    classical = json.loads((EVAL_DIR / "classical_results.json").read_text(encoding="utf-8"))
    bilstm_res = json.loads((EVAL_DIR / "bilstm_results.json").read_text(encoding="utf-8"))
    tr_res = json.loads((EVAL_DIR / "transformer_results.json").read_text(encoding="utf-8"))
    multi_res = json.loads((EVAL_DIR / "multilingual_results.json").read_text(encoding="utf-8"))

    rows = [
        {"model": "Complement NB\n(Tuned)", "test_acc": classical["ComplementNB"]["test"]["accuracy"], "test_f1": classical["ComplementNB"]["test"]["macro_f1"]},
        {"model": "BiLSTM + Attn\n(From Scratch)", "test_acc": bilstm_res["test"]["accuracy"], "test_f1": bilstm_res["test"]["macro_f1"]},
        {"model": "TF-IDF + LinearSVC\n(Tuned)", "test_acc": classical["Tuned_TFIDF_LinearSVC"]["test"]["accuracy"], "test_f1": classical["Tuned_TFIDF_LinearSVC"]["test"]["macro_f1"]},
        {"model": "TF-IDF + LogReg\n(Tuned)", "test_acc": classical["Tuned_TFIDF_LogReg"]["test"]["accuracy"], "test_f1": classical["Tuned_TFIDF_LogReg"]["test"]["macro_f1"]},
        {"model": "XLM-RoBERTa\n(EN+TR Stage 1)", "test_acc": multi_res["en_tweeteval_test"]["accuracy"], "test_f1": multi_res["en_tweeteval_test"]["macro_f1"]},
        {"model": "DistilRoBERTa\n(Fine-Tuned EN)", "test_acc": tr_res["test"]["accuracy"], "test_f1": tr_res["test"]["macro_f1"]},
    ]

    with (EVAL_DIR / "final_benchmark_summary.json").open("w", encoding="utf-8") as fh:
        json.dump({"benchmark": "TweetEval Test (N=12,284 real human-annotated samples)", "models": rows, "quantization": quant_report}, fh, indent=2)

    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11, 4.6))
    b1 = ax.bar(x - w / 2, [r["test_acc"] for r in rows], w, label="Accuracy", color="#3b82f6")
    b2 = ax.bar(x + w / 2, [r["test_f1"] for r in rows], w, label="Macro-F1", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.45, 0.78)
    ax.set_ylabel("Score")
    ax.set_title("Cross-Architecture Benchmark on Real TweetEval Test Set (N = 12,284)")
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "model_comparison_chart.png", dpi=180)
    plt.close(fig)
    print("Updated eval/model_comparison_chart.png (100% real TweetEval Test)")


if __name__ == "__main__":
    main()

"""Post-training INT8 quantization benchmark and unified cross-model evaluation report."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.data_utils import (
    EVAL_DIR,
    LABEL_NAMES,
    MODELS_DIR,
    load_youtube_domain_test,
    preprocess_cleaned,
    preprocess_transformer,
)
from training.train_bilstm import BiLSTMAttentionClassifier, encode_text


def _predict_hf_cpu(model, tokenizer, texts: list[str], batch_size: int = 32) -> tuple[list[int], float]:
    model.eval()
    t0 = time.perf_counter()
    preds: list[int] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i : i + batch_size], padding=True, truncation=True, max_length=96, return_tensors="pt")
            logits = model(**enc).logits
            preds.extend(logits.argmax(dim=-1).tolist())
    elapsed = time.perf_counter() - t0
    return preds, elapsed


def run_optimization_and_summary() -> None:
    yt_df = load_youtube_domain_test()
    y_yt = yt_df["label"].tolist()
    texts_clean = [preprocess_cleaned(t, demojize=True) for t in yt_df["text"]]
    texts_tr = [preprocess_transformer(t) for t in yt_df["text"]]

    # 1. INT8 Dynamic Quantization Benchmark on Fine-Tuned DistilRoBERTa (CPU)
    model_dir = MODELS_DIR / "distilroberta_finetuned"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    fp32_model = AutoModelForSequenceClassification.from_pretrained(model_dir).to("cpu").eval()

    # Measure FP32
    fp32_preds, fp32_sec = _predict_hf_cpu(fp32_model, tokenizer, texts_tr)
    fp32_size_mb = sum(p.numel() * p.element_size() for p in fp32_model.parameters()) / (1024 * 1024)

    # Apply Dynamic INT8 Quantization to Linear layers
    int8_model = torch.ao.quantization.quantize_dynamic(
        fp32_model, {nn.Linear}, dtype=torch.qint8
    )
    int8_path = MODELS_DIR / "distilroberta_int8.pt"
    torch.save(int8_model.state_dict(), int8_path)
    int8_size_mb = int8_path.stat().st_size / (1024 * 1024)

    int8_preds, int8_sec = _predict_hf_cpu(int8_model, tokenizer, texts_tr)

    quant_report = {
        "fp32": {
            "accuracy": round(float(accuracy_score(y_yt, fp32_preds)), 4),
            "macro_f1": round(float(f1_score(y_yt, fp32_preds, average="macro")), 4),
            "cpu_total_sec": round(fp32_sec, 3),
            "ms_per_comment": round(1000.0 * fp32_sec / len(texts_tr), 2),
            "size_mb": round(fp32_size_mb, 1),
        },
        "int8_dynamic": {
            "accuracy": round(float(accuracy_score(y_yt, int8_preds)), 4),
            "macro_f1": round(float(f1_score(y_yt, int8_preds, average="macro")), 4),
            "cpu_total_sec": round(int8_sec, 3),
            "ms_per_comment": round(1000.0 * int8_sec / len(texts_tr), 2),
            "size_mb": round(int8_size_mb, 1),
            "speedup_x": round(fp32_sec / max(int8_sec, 1e-6), 2),
            "size_reduction_pct": round(100.0 * (1.0 - int8_size_mb / fp32_size_mb), 1),
        },
    }
    with (EVAL_DIR / "quantization_benchmark.json").open("w", encoding="utf-8") as fh:
        json.dump(quant_report, fh, indent=2)

    print("=== INT8 Dynamic Quantization Benchmark (CPU) ===")
    print(json.dumps(quant_report, indent=2))

    # 2. Load predictions for Confusion Matrices (Classical LogReg, BiLSTM, Fine-Tuned DistilRoBERTa)
    lr_model = joblib.load(MODELS_DIR / "classical_tfidf_logreg.joblib")
    lr_preds = lr_model.predict(texts_clean).tolist()

    ckpt = torch.load(MODELS_DIR / "bilstm_attention.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    bilstm = BiLSTMAttentionClassifier(
        vocab_size=cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        num_classes=cfg["num_classes"],
        dropout=cfg["dropout"],
    )
    bilstm.load_state_dict(ckpt["state_dict"])
    bilstm.eval()
    with torch.no_grad():
        x_tensor = torch.tensor([encode_text(t, ckpt["vocab"], cfg["max_len"]) for t in texts_clean], dtype=torch.long)
        bilstm_preds = bilstm(x_tensor).argmax(dim=-1).tolist()

    # Side-by-side Confusion Matrices on YouTube Domain Test
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    panels = [
        ("Tuned TF-IDF + LogReg", lr_preds, "Blues"),
        ("Custom BiLSTM + Attention", bilstm_preds, "Purples"),
        ("Fine-Tuned DistilRoBERTa", fp32_preds, "Greens"),
    ]
    for ax, (title, preds, cmap) in zip(axes, panels):
        cm = confusion_matrix(y_yt, preds, labels=[0, 1, 2])
        f1 = f1_score(y_yt, preds, average="macro")
        ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES).plot(ax=ax, cmap=cmap, colorbar=False)
        ax.set_title(f"{title}\nYouTube Macro-F1: {f1:.3f}")
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "confusion_matrices.png", dpi=180)
    plt.close(fig)

    # 3. Unified Benchmark Table & Bar Chart
    classical = json.loads((EVAL_DIR / "classical_results.json").read_text(encoding="utf-8"))
    bilstm_res = json.loads((EVAL_DIR / "bilstm_results.json").read_text(encoding="utf-8"))
    tr_res = json.loads((EVAL_DIR / "transformer_results.json").read_text(encoding="utf-8"))

    rows = [
        {
            "model": "Complement NB (Tuned)",
            "tweeteval_test_f1": classical["ComplementNB"]["test"]["macro_f1"],
            "tweeteval_test_acc": classical["ComplementNB"]["test"]["accuracy"],
            "youtube_test_f1": classical["ComplementNB"]["youtube_test"]["macro_f1"],
            "youtube_test_acc": classical["ComplementNB"]["youtube_test"]["accuracy"],
        },
        {
            "model": "TF-IDF + LinearSVC (Tuned)",
            "tweeteval_test_f1": classical["Tuned_TFIDF_LinearSVC"]["test"]["macro_f1"],
            "tweeteval_test_acc": classical["Tuned_TFIDF_LinearSVC"]["test"]["accuracy"],
            "youtube_test_f1": classical["Tuned_TFIDF_LinearSVC"]["youtube_test"]["macro_f1"],
            "youtube_test_acc": classical["Tuned_TFIDF_LinearSVC"]["youtube_test"]["accuracy"],
        },
        {
            "model": "TF-IDF + LogReg (Tuned)",
            "tweeteval_test_f1": classical["Tuned_TFIDF_LogReg"]["test"]["macro_f1"],
            "tweeteval_test_acc": classical["Tuned_TFIDF_LogReg"]["test"]["accuracy"],
            "youtube_test_f1": classical["Tuned_TFIDF_LogReg"]["youtube_test"]["macro_f1"],
            "youtube_test_acc": classical["Tuned_TFIDF_LogReg"]["youtube_test"]["accuracy"],
        },
        {
            "model": "BiLSTM + Attention (Scratch)",
            "tweeteval_test_f1": bilstm_res["test"]["macro_f1"],
            "tweeteval_test_acc": bilstm_res["test"]["accuracy"],
            "youtube_test_f1": bilstm_res["youtube_test"]["macro_f1"],
            "youtube_test_acc": bilstm_res["youtube_test"]["accuracy"],
        },
        {
            "model": "Fine-Tuned DistilRoBERTa (FP32)",
            "tweeteval_test_f1": tr_res["test"]["macro_f1"],
            "tweeteval_test_acc": tr_res["test"]["accuracy"],
            "youtube_test_f1": tr_res["youtube_test"]["macro_f1"],
            "youtube_test_acc": tr_res["youtube_test"]["accuracy"],
        },
    ]

    with (EVAL_DIR / "final_benchmark_summary.json").open("w", encoding="utf-8") as fh:
        json.dump({"models": rows, "quantization": quant_report}, fh, indent=2)

    # Grouped Bar Chart
    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11, 4.8))
    b1 = ax.bar(x - w / 2, [r["tweeteval_test_f1"] for r in rows], w, label="TweetEval Test (N=12,284)", color="#3b82f6")
    b2 = ax.bar(x + w / 2, [r["youtube_test_f1"] for r in rows], w, label="YouTube Domain Test (N=90)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1-Score")
    ax.set_title("Model Architecture Comparison: In-Domain vs. YouTube Domain-Transfer Macro-F1")
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "model_comparison_chart.png", dpi=180)
    plt.close(fig)
    print("\nSaved unified benchmark summary & plots -> eval/final_benchmark_summary.json")


if __name__ == "__main__":
    run_optimization_and_summary()

"""Benchmark Baseline (TF-IDF + LogisticRegression) vs Transformer on labeled YouTube comments."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp_engine import DEFAULT_MODEL_NAME, SentimentEngine
from src.preprocess import clean_text_for_tfidf, clean_text_for_transformer

LABELS = ["negative", "neutral", "positive"]


def run_evaluation(csv_path: Path) -> None:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].str.strip().str.lower()

    y_true = df["label"].tolist()
    texts_tfidf = [clean_text_for_tfidf(t) for t in df["text"]]
    texts_transformer = [clean_text_for_transformer(t) for t in df["text"]]

    print(f"Değerlendirme veri seti: {len(df)} etiketli yorum")
    print(df["label"].value_counts().to_string())
    print("-" * 60)

    # 1. Baseline: TF-IDF + Logistic Regression (5-Fold Stratified CV)
    baseline_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=3000)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_baseline = cross_val_predict(baseline_pipe, texts_tfidf, y_true, cv=cv)

    baseline_metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred_baseline)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred_baseline, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred_baseline, average="weighted")), 4),
    }
    print("[Baseline: TF-IDF + LogisticRegression (5-Fold CV)]")
    print(classification_report(y_true, y_pred_baseline, labels=LABELS, digits=4))

    # 2. Pre-trained Transformer (Zero-Shot on YouTube comments)
    engine = SentimentEngine(DEFAULT_MODEL_NAME)
    preds = engine.predict_batch(texts_transformer, batch_size=32)
    y_pred_transformer = [p["label"] for p in preds]

    transformer_metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred_transformer)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred_transformer, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred_transformer, average="weighted")), 4),
    }
    print(f"[Transformer: {DEFAULT_MODEL_NAME}]")
    print(classification_report(y_true, y_pred_transformer, labels=LABELS, digits=4))

    # Save JSON metrics
    out_dir = csv_path.parent
    summary = {
        "dataset_size": len(df),
        "baseline_tfidf_logreg_5fold": baseline_metrics,
        "transformer_xlm_roberta": transformer_metrics,
    }
    metrics_path = out_dir / "comparison_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # Save side-by-side Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cm_base = confusion_matrix(y_true, y_pred_baseline, labels=LABELS)
    ConfusionMatrixDisplay(cm_base, display_labels=LABELS).plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title(f"Baseline TF-IDF + LogReg\nMacro-F1: {baseline_metrics['macro_f1']:.3f}")

    cm_tr = confusion_matrix(y_true, y_pred_transformer, labels=LABELS)
    ConfusionMatrixDisplay(cm_tr, display_labels=LABELS).plot(ax=axes[1], cmap="Greens", colorbar=False)
    axes[1].set_title(f"XLM-RoBERTa Sentiment\nMacro-F1: {transformer_metrics['macro_f1']:.3f}")

    plt.tight_layout()
    cm_path = out_dir / "confusion_matrices.png"
    plt.savefig(cm_path, dpi=180)
    plt.close(fig)

    print(f"Sonuçlar kaydedildi: {metrics_path}")
    print(f"Confusion Matrix kaydedildi: {cm_path}")


if __name__ == "__main__":
    default_csv = Path(__file__).resolve().parent / "sample_labeled_comments.csv"
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else default_csv
    run_evaluation(target)

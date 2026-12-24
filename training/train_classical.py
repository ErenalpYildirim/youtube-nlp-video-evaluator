"""Classical ML training: Preprocessing ablation study + GridSearchCV hyperparameter tuning."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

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
    preprocess_raw,
    save_dataset_eda_plot,
)


def _eval_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
    }


def run_ablation_study(train_df, val_df) -> list[dict]:
    """Quantitatively measure the impact of text preprocessing & feature engineering."""
    print("\n=== Experiment A: Preprocessing & Feature Ablation Study ===")
    y_train = train_df["label"].values
    y_val = val_df["label"].values

    configs = [
        (
            "1. Raw Text + Word Unigrams",
            [preprocess_raw(t) for t in train_df["text"]],
            [preprocess_raw(t) for t in val_df["text"]],
            TfidfVectorizer(ngram_range=(1, 1), max_features=30000),
        ),
        (
            "2. Cleaned (No Emojis) + Word Unigrams",
            [preprocess_cleaned(t, demojize=False) for t in train_df["text"]],
            [preprocess_cleaned(t, demojize=False) for t in val_df["text"]],
            TfidfVectorizer(ngram_range=(1, 1), max_features=30000),
        ),
        (
            "3. Cleaned + Emoji Tokens + Word (1-2 grams)",
            [preprocess_cleaned(t, demojize=True) for t in train_df["text"]],
            [preprocess_cleaned(t, demojize=True) for t in val_df["text"]],
            TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True, min_df=2),
        ),
        (
            "4. Cleaned + Emoji + Word(1-2) & Char(3-5) Union",
            [preprocess_cleaned(t, demojize=True) for t in train_df["text"]],
            [preprocess_cleaned(t, demojize=True) for t in val_df["text"]],
            FeatureUnion(
                [
                    ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=45000, sublinear_tf=True, min_df=2)),
                    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=45000, sublinear_tf=True, min_df=3)),
                ]
            ),
        ),
    ]

    results = []
    for name, x_tr, x_va, vec in configs:
        pipe = Pipeline([("vec", vec), ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"))])
        pipe.fit(x_tr, y_train)
        preds = pipe.predict(x_va)
        metrics = _eval_metrics(y_val, preds)
        print(f"  {name:50s} | Val Acc: {metrics['accuracy']:.4f} | Val Macro-F1: {metrics['macro_f1']:.4f}")
        results.append({"variant": name, **metrics})

    # Save ablation chart
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    labels = [r["variant"] for r in results]
    f1s = [r["macro_f1"] for r in results]
    bars = ax.barh(labels, f1s, color=["#94a3b8", "#60a5fa", "#3b82f6", "#1d4ed8"])
    ax.set_xlim(max(0.0, min(f1s) - 0.05), min(1.0, max(f1s) + 0.05))
    ax.set_xlabel("Validation Macro-F1")
    ax.set_title("Preprocessing & Feature Engineering Ablation Study (TweetEval Validation)")
    ax.invert_yaxis()
    for bar, val in zip(bars, f1s):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "ablation_study.png", dpi=180)
    plt.close(fig)

    with (EVAL_DIR / "ablation_results.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    return results


def train_and_tune_classical() -> None:
    t0 = time.time()
    splits = load_tweet_eval_sentiment()
    yt_df = load_youtube_domain_test()
    save_dataset_eda_plot(splits, yt_df)

    train_df, val_df, test_df = splits["train"], splits["validation"], splits["test"]
    run_ablation_study(train_df, val_df)

    print("\n=== Experiment B: Hyperparameter Optimization (GridSearchCV, 3-Fold CV) ===")
    x_train = [preprocess_cleaned(t, demojize=True) for t in train_df["text"]]
    y_train = train_df["label"].values
    x_val = [preprocess_cleaned(t, demojize=True) for t in val_df["text"]]
    y_val = val_df["label"].values
    x_test = [preprocess_cleaned(t, demojize=True) for t in test_df["text"]]
    y_test = test_df["label"].values
    x_yt = [preprocess_cleaned(t, demojize=True) for t in yt_df["text"]]
    y_yt = yt_df["label"].values

    # Shared rich vectorizer (fit inside CV folds cleanly)
    def make_union():
        return FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=45000, sublinear_tf=True, min_df=2)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=45000, sublinear_tf=True, min_df=3)),
            ]
        )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    all_results = {}

    # 1. Complement Naive Bayes
    print("\n[1/3] Tuning TF-IDF + Complement Naive Bayes...")
    nb_pipe = Pipeline([("vec", TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True, min_df=2)), ("clf", ComplementNB())])
    nb_grid = GridSearchCV(nb_pipe, {"clf__alpha": [0.25, 0.5, 1.0, 2.0]}, scoring="f1_macro", cv=cv, n_jobs=-1)
    nb_grid.fit(x_train, y_train)
    best_nb = nb_grid.best_estimator_
    all_results["ComplementNB"] = {
        "best_params": nb_grid.best_params_,
        "cv_macro_f1": round(float(nb_grid.best_score_), 4),
        "val": _eval_metrics(y_val, best_nb.predict(x_val)),
        "test": _eval_metrics(y_test, best_nb.predict(x_test)),
        "youtube_test": _eval_metrics(y_yt, best_nb.predict(x_yt)),
    }
    print("  Best:", nb_grid.best_params_, "| Test Macro-F1:", all_results["ComplementNB"]["test"]["macro_f1"], "| YouTube F1:", all_results["ComplementNB"]["youtube_test"]["macro_f1"])

    # 2. Logistic Regression (Word + Char FeatureUnion)
    print("\n[2/3] Tuning TF-IDF (Word+Char) + Logistic Regression...")
    lr_pipe = Pipeline([("vec", make_union()), ("clf", LogisticRegression(max_iter=1000))])
    lr_grid = GridSearchCV(
        lr_pipe,
        {"clf__C": [0.5, 1.0, 2.0], "clf__class_weight": [None, "balanced"]},
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(x_train, y_train)
    best_lr = lr_grid.best_estimator_
    all_results["Tuned_TFIDF_LogReg"] = {
        "best_params": lr_grid.best_params_,
        "cv_macro_f1": round(float(lr_grid.best_score_), 4),
        "val": _eval_metrics(y_val, best_lr.predict(x_val)),
        "test": _eval_metrics(y_test, best_lr.predict(x_test)),
        "youtube_test": _eval_metrics(y_yt, best_lr.predict(x_yt)),
    }
    print("  Best:", lr_grid.best_params_, "| Test Macro-F1:", all_results["Tuned_TFIDF_LogReg"]["test"]["macro_f1"], "| YouTube F1:", all_results["Tuned_TFIDF_LogReg"]["youtube_test"]["macro_f1"])
    joblib.dump(best_lr, MODELS_DIR / "classical_tfidf_logreg.joblib")

    # 3. LinearSVC (calibrated for probabilities)
    print("\n[3/3] Tuning TF-IDF (Word+Char) + LinearSVC...")
    svc_pipe = Pipeline([("vec", make_union()), ("clf", LinearSVC(random_state=42))])
    svc_grid = GridSearchCV(
        svc_pipe,
        {"clf__C": [0.25, 0.5, 1.0], "clf__class_weight": [None, "balanced"]},
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
    )
    svc_grid.fit(x_train, y_train)
    best_svc_params = svc_grid.best_params_
    # Fit calibrated version so it also produces calibrated probabilities
    cal_svc = Pipeline(
        [
            ("vec", make_union()),
            (
                "clf",
                CalibratedClassifierCV(
                    LinearSVC(
                        C=best_svc_params["clf__C"],
                        class_weight=best_svc_params["clf__class_weight"],
                        random_state=42,
                    ),
                    cv=3,
                ),
            ),
        ]
    )
    cal_svc.fit(x_train, y_train)
    all_results["Tuned_TFIDF_LinearSVC"] = {
        "best_params": best_svc_params,
        "cv_macro_f1": round(float(svc_grid.best_score_), 4),
        "val": _eval_metrics(y_val, cal_svc.predict(x_val)),
        "test": _eval_metrics(y_test, cal_svc.predict(x_test)),
        "youtube_test": _eval_metrics(y_yt, cal_svc.predict(x_yt)),
    }
    print("  Best:", best_svc_params, "| Test Macro-F1:", all_results["Tuned_TFIDF_LinearSVC"]["test"]["macro_f1"], "| YouTube F1:", all_results["Tuned_TFIDF_LinearSVC"]["youtube_test"]["macro_f1"])
    joblib.dump(cal_svc, MODELS_DIR / "classical_tfidf_svc.joblib")

    print("\n[Best Classical Model — YouTube Test Classification Report]")
    print(classification_report(y_yt, best_lr.predict(x_yt), target_names=LABEL_NAMES, digits=4))

    out_path = EVAL_DIR / "classical_results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nSaved classical models & results in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    train_and_tune_classical()

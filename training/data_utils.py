"""Dataset loading, preprocessing variants, and EDA plotting for model training."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import emoji
import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval"
MODELS_DIR = PROJECT_ROOT / "models"
EVAL_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

LABEL_NAMES = ["negative", "neutral", "positive"]
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}
ID2LABEL = {i: name for i, name in enumerate(LABEL_NAMES)}

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
HTML_RE = re.compile(r"<[^>]+>")
ELONG_RE = re.compile(r"(.)\1{2,}")
NON_ALNUM_RE = re.compile(r"[^a-z0-9_'\s]")
SPACE_RE = re.compile(r"\s+")


def preprocess_raw(text: str) -> str:
    return SPACE_RE.sub(" ", str(text or "")).strip()


def preprocess_cleaned(text: str, demojize: bool = True) -> str:
    """Classical/RNN preprocessing with optional emoji-to-token conversion."""
    s = html.unescape(str(text or ""))
    s = HTML_RE.sub(" ", s)
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    if demojize:
        s = emoji.demojize(s, delimiters=(" emoji_", " "))
    else:
        s = emoji.replace_emoji(s, replace=" ")
    s = s.lower()
    s = ELONG_RE.sub(r"\1\1", s)
    s = NON_ALNUM_RE.sub(" ", s)
    s = SPACE_RE.sub(" ", s).strip()
    return s


def preprocess_transformer(text: str) -> str:
    """Light cleaning for RoBERTa/DistilRoBERTa preserving casing, emojis, and punctuation."""
    s = html.unescape(str(text or ""))
    s = HTML_RE.sub(" ", s)
    s = URL_RE.sub("http", s)
    s = MENTION_RE.sub("@user", s)
    s = ELONG_RE.sub(r"\1\1", s)
    s = SPACE_RE.sub(" ", s).strip()
    return s


def load_tweet_eval_sentiment() -> dict[str, pd.DataFrame]:
    """Load the 3-class cardiffnlp/tweet_eval sentiment benchmark."""
    ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
    splits: dict[str, pd.DataFrame] = {}
    for split_name in ["train", "validation", "test"]:
        df = ds[split_name].to_pandas()[["text", "label"]].copy()
        df["label"] = df["label"].astype(int)
        splits[split_name] = df
    return splits


def load_youtube_domain_test() -> pd.DataFrame:
    """Load our labeled English YouTube comments domain-transfer test set."""
    csv_path = EVAL_DIR / "youtube_test_en.csv"
    df = pd.read_csv(csv_path).dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].str.strip().str.lower().map(LABEL2ID).astype(int)
    return df


def save_dataset_eda_plot(splits: dict[str, pd.DataFrame], yt_df: pd.DataFrame) -> Path:
    """Generate class distribution chart for the report's Dataset section."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: TweetEval train/val/test class distribution
    split_counts = {}
    for name, df in splits.items():
        counts = df["label"].value_counts().reindex([0, 1, 2], fill_value=0)
        split_counts[name.capitalize()] = counts.values

    plot_df = pd.DataFrame(split_counts, index=["Negative", "Neutral", "Positive"])
    plot_df.plot(kind="bar", ax=axes[0], color=["#2563eb", "#f59e0b", "#10b981"])
    axes[0].set_title("TweetEval Sentiment Dataset Split Distribution")
    axes[0].set_ylabel("Number of Samples")
    axes[0].tick_params(axis="x", rotation=0)

    # Right: YouTube domain-transfer test distribution
    yt_counts = yt_df["label"].value_counts().reindex([0, 1, 2], fill_value=0)
    axes[1].bar(["Negative", "Neutral", "Positive"], yt_counts.values, color=["#ef4444", "#94a3b8", "#22c55e"])
    axes[1].set_title(f"YouTube Domain-Transfer Test Set (N={len(yt_df)})")
    axes[1].set_ylabel("Number of Comments")

    plt.tight_layout()
    out_path = EVAL_DIR / "dataset_distribution.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path

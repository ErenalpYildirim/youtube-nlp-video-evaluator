"""NLP Engine supporting our trained models (Fine-Tuned DistilRoBERTa, BiLSTM+Attention, Tuned TF-IDF+LogReg)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from training.data_utils import MODELS_DIR, preprocess_cleaned, preprocess_transformer
from training.train_bilstm import BiLSTMAttentionClassifier, encode_text

FINETUNED_XLMR_DIR = MODELS_DIR / "xlmr_multilingual_finetuned"
FINETUNED_DIR = MODELS_DIR / "distilroberta_finetuned"
BILSTM_CKPT = MODELS_DIR / "bilstm_attention.pt"
CLASSICAL_JOBLIB = MODELS_DIR / "classical_tfidf_logreg.joblib"
FALLBACK_MULTILINGUAL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

MODEL_REGISTRY = {
    "finetuned_xlmr_multilingual": {
        "display_name": "Fine-Tuned XLM-RoBERTa (EN + TR)",
        "type": "hf_local_or_hub",
        "path": FINETUNED_XLMR_DIR,
        "hf_repo": "erenalpyildirim/youtube-sentiment-xlmr-en-tr",
        "badge": "⭐ Best Overall (Recommended)",
        "description": "Bilingual (EN + TR) Transformer adapted on human-labeled GoEmotions, TweetEval & Winvoker. Lowest false negatives on real videos (TR F1: 0.913 · GoEmotions F1: 0.740).",
    },
    "finetuned_distilroberta": {
        "display_name": "Fine-Tuned DistilRoBERTa (EN)",
        "type": "hf_local_or_hub",
        "path": FINETUNED_DIR,
        "hf_repo": "erenalpyildirim/youtube-sentiment-distilroberta-en",
        "badge": "⚡ Fast English Transformer",
        "description": "Lightweight fine-tuned Transformer for English videos (TweetEval Test F1: 0.691 across 12.3K comments). Faster CPU inference than XLM-RoBERTa.",
    },
    "custom_bilstm": {
        "display_name": "Custom BiLSTM + Attention (EN)",
        "type": "bilstm",
        "path": BILSTM_CKPT,
        "badge": "🧠 Neural Baseline (Scratch)",
        "description": "2-layer PyTorch BiLSTM with additive self-attention trained from scratch for English comments (TweetEval Test F1: 0.583).",
    },
    "tuned_tfidf_logreg": {
        "display_name": "Tuned TF-IDF + Logistic Regression (EN)",
        "type": "classical",
        "path": CLASSICAL_JOBLIB,
        "badge": "🚀 Ultra-Fast Classical ML",
        "description": "GridSearchCV-tuned Word+Char TF-IDF + Logistic Regression for English comments (TweetEval Test F1: 0.615). Near-instant CPU speed.",
    },
    "multilingual_xlmr": {
        "display_name": "XLM-RoBERTa Pretrained (EN + TR)",
        "type": "hf_hub",
        "path": FALLBACK_MULTILINGUAL,
        "badge": "🌐 Pre-trained Multilingual",
        "description": "Off-the-shelf multilingual Twitter-trained XLM-RoBERTa supporting both English and Turkish without local fine-tuned weights.",
    },
}

STOPWORDS_EN_TR = {
    # English stopwords & generic YouTube fillers
    "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "all", "can", "from", "just", "they",
    "their", "about", "there", "when", "who", "will", "would", "could", "should",
    "very", "really", "much", "more", "some", "into", "than", "then", "them", "been",
    "being", "also", "only", "here", "make", "made", "like", "dont", "cant", "its",
    "did", "does", "doing", "get", "got", "one", "two", "out", "how", "why", "too",
    "video", "videos", "youtube", "channel", "watch", "watching", "watched", "guy",
    "man", "people", "comment", "comments", "please", "thank", "thanks", "years",
    "year", "time", "still", "even", "now", "way", "see", "know", "think", "going",
    "because", "actually", "literally", "something", "anything", "everything", "someone",
    "always", "never", "every", "first", "second", "part", "back", "after", "before",
    # Turkish stopwords (in case multilingual videos are analyzed)
    "ve", "veya", "da", "de", "ki", "bu", "bir", "ben", "sen", "biz", "ama", "için",
    "ile", "gibi", "kadar", "daha", "çok", "cok", "hiç", "her", "şey", "nasıl", "var",
    "yok", "olan", "olarak", "oldu", "olmuş", "olur", "değil", "bence", "hocam", "abi",
}

ASPECT_KEYWORDS: dict[str, list[str]] = {
    "Explanation & Clarity": [
        "explain", "explanation", "explained", "clear", "clearly", "clarity",
        "understand", "understood", "intuition", "intuitive", "teaching", "teacher",
        "simple", "confusing", "confused", "unclear", "disorganized", "superficial",
        "anlatım", "anlaşılır", "karmaşık",
    ],
    "Content & Accuracy": [
        "content", "quality", "information", "info", "example", "examples", "code",
        "math", "formula", "accurate", "wrong", "mistake", "mistakes", "outdated",
        "broken", "detailed", "depth", "research", "clickbait", "misleading",
        "içerik", "bilgi", "örnek", "hatalı",
    ],
    "Audio & Visuals": [
        "audio", "sound", "mic", "microphone", "voice", "music", "loud", "quiet",
        "volume", "static", "noise", "visual", "visuals", "visualizations", "animation",
        "animations", "graphics", "slides", "screen", "blurry", "resolution", "sync",
        "ses", "mikrofon", "görüntü",
    ],
    "Pacing & Editing": [
        "pace", "pacing", "editing", "edit", "fast", "slow", "rushed", "long", "short",
        "boring", "monotone", "engaging", "rambling", "cuts", "sponsor", "ads",
        "kurgu", "hızlı", "sıkıcı",
    ],
    "Usefulness & Value": [
        "helpful", "useful", "useless", "saved", "exam", "interview", "learned",
        "learning", "tutorial", "guide", "course", "worth", "waste", "recommend",
        "recommended", "practical", "gold", "faydalı", "yararlı",
    ],
}


def get_available_models() -> list[tuple[str, str]]:
    """Return list of (model_key, display_name) for models ready locally or on Hugging Face Hub."""
    available: list[tuple[str, str]] = []
    for key, info in MODEL_REGISTRY.items():
        mtype = info["type"]
        if mtype in {"hf_hub", "hf_local_or_hub"}:
            available.append((key, info["display_name"]))
        else:
            path = Path(info["path"])
            if path.exists():
                available.append((key, info["display_name"]))
    return available


def _normalize_label(raw_label: str) -> str:
    low = str(raw_label).strip().lower()
    if "pos" in low or low == "label_2" or low == "2":
        return "positive"
    if "neg" in low or low == "label_0" or low == "0":
        return "negative"
    if "neu" in low or low == "label_1" or low == "1":
        return "neutral"
    return low


class SentimentEngine:
    """Unified inference wrapper for Fine-Tuned DistilRoBERTa, BiLSTM+Attention, and TF-IDF+LogReg."""

    def __init__(self, model_key: str = "finetuned_distilroberta", device: str | None = None):
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model key: {model_key}")

        info = MODEL_REGISTRY[model_key]
        self.model_key = model_key
        self.model_name = info["display_name"]
        self.model_type = info["type"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if self.model_type in {"hf_local_or_hub", "hf_local", "hf_hub"}:
            local_path = Path(str(info["path"]))
            if self.model_type == "hf_local_or_hub":
                source = str(local_path) if local_path.exists() else info["hf_repo"]
            elif self.model_type == "hf_local":
                source = str(local_path) if local_path.exists() else FALLBACK_MULTILINGUAL
            else:
                source = str(info["path"])
            self.tokenizer = AutoTokenizer.from_pretrained(source)
            self.model = AutoModelForSequenceClassification.from_pretrained(source)
            self.model.to(self.device)
            self.model.eval()
            self.id2label = {
                int(idx): _normalize_label(lbl)
                for idx, lbl in self.model.config.id2label.items()
            }

        elif self.model_type == "bilstm":
            ckpt = torch.load(info["path"], map_location=self.device, weights_only=False)
            cfg = ckpt["config"]
            self.vocab = ckpt["vocab"]
            self.max_len = cfg["max_len"]
            self.model = BiLSTMAttentionClassifier(
                vocab_size=cfg["vocab_size"],
                embed_dim=cfg["embed_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"],
                num_classes=cfg["num_classes"],
                dropout=cfg["dropout"],
            )
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(self.device)
            self.model.eval()
            self.id2label = {0: "negative", 1: "neutral", 2: "positive"}

        elif self.model_type == "classical":
            self.pipeline = joblib.load(info["path"])
            self.id2label = {0: "negative", 1: "neutral", 2: "positive"}

    def _format_probs(self, probs_array: np.ndarray) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for row in probs_array:
            prob_map = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
            for idx, p in enumerate(row):
                lbl = self.id2label.get(idx, "neutral")
                if lbl in prob_map:
                    prob_map[lbl] = float(p)
            pred_label = max(prob_map, key=prob_map.get)
            continuous_score = float(prob_map["positive"] - prob_map["negative"])
            results.append(
                {
                    "label": pred_label,
                    "score": round(continuous_score, 4),
                    "probs": {k: round(v, 4) for k, v in prob_map.items()},
                }
            )
        return results

    def predict_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        max_length: int = 128,
        progress_callback: Callable[[float], None] | None = None,
    ) -> list[dict[str, Any]]:
        if not texts:
            return []

        if self.model_type == "classical":
            cleaned = [preprocess_cleaned(t, demojize=True) for t in texts]
            probs = self.pipeline.predict_proba(cleaned)
            if progress_callback:
                progress_callback(1.0)
            return self._format_probs(probs)

        if self.model_type == "bilstm":
            cleaned = [preprocess_cleaned(t, demojize=True) for t in texts]
            results: list[dict[str, Any]] = []
            total = len(cleaned)
            with torch.no_grad():
                for start in range(0, total, batch_size):
                    batch = cleaned[start : start + batch_size]
                    ids = torch.tensor(
                        [encode_text(t, self.vocab, self.max_len) for t in batch],
                        dtype=torch.long,
                        device=self.device,
                    )
                    logits = self.model(ids)
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                    results.extend(self._format_probs(probs))
                    if progress_callback:
                        progress_callback(min(1.0, (start + len(batch)) / total))
            return results

        # HuggingFace Transformer (Fine-Tuned DistilRoBERTa or Fallback XLM-R)
        prepared = [preprocess_transformer(t) for t in texts]
        results = []
        total = len(prepared)
        with torch.no_grad():
            for start in range(0, total, batch_size):
                batch = prepared[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                results.extend(self._format_probs(probs))
                if progress_callback:
                    progress_callback(min(1.0, (start + len(batch)) / total))
        return results


def extract_topics_with_sentiment(
    analyzed_comments: list[dict[str, Any]], top_k: int = 12
) -> list[dict[str, Any]]:
    """Extract top TF-IDF unigrams/bigrams and compute each topic's mean sentiment."""
    corpus = [c.get("tfidf_text", "") for c in analyzed_comments]
    non_empty = [t for t in corpus if t.strip()]
    if len(non_empty) < 3:
        return []

    min_df = 2 if len(non_empty) >= 15 else 1
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=250,
        min_df=min_df,
        max_df=0.85,
        stop_words=list(STOPWORDS_EN_TR),
        token_pattern=r"(?u)\b[a-zçğıöşü]{3,}\b",
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        return []

    feature_names = vectorizer.get_feature_names_out()
    if len(feature_names) == 0:
        return []

    mean_tfidf = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
    top_indices = mean_tfidf.argsort()[::-1][: top_k * 2]

    topics: list[dict[str, Any]] = []
    seen_terms: set[str] = set()

    for idx in top_indices:
        term = str(feature_names[idx])
        if term in seen_terms:
            continue
        col_nonzero = tfidf_matrix[:, idx].nonzero()[0]
        if len(col_nonzero) == 0:
            continue
        scores = [analyzed_comments[i]["score"] for i in col_nonzero]
        topics.append(
            {
                "term": term,
                "count": int(len(col_nonzero)),
                "avg_sentiment": round(float(np.mean(scores)), 3),
                "tfidf_weight": round(float(mean_tfidf[idx]), 4),
            }
        )
        seen_terms.add(term)
        if len(topics) >= top_k:
            break

    topics.sort(key=lambda x: (x["count"], x["tfidf_weight"]), reverse=True)
    return topics


def extract_aspect_scores(analyzed_comments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute sentiment breakdown across 5 predefined video quality aspects."""
    aspect_results: list[dict[str, Any]] = []

    for aspect_name, keywords in ASPECT_KEYWORDS.items():
        matched_scores: list[float] = []
        pos_count = 0
        neg_count = 0

        for comment in analyzed_comments:
            tokens_text = comment.get("tfidf_text", "")
            token_set = set(tokens_text.split())
            if any(
                (kw in token_set) if " " not in kw else (f" {kw} " in f" {tokens_text} ")
                for kw in keywords
            ):
                matched_scores.append(comment["score"])
                if comment["label"] == "positive":
                    pos_count += 1
                elif comment["label"] == "negative":
                    neg_count += 1

        if matched_scores:
            avg_s = float(np.mean(matched_scores))
            aspect_results.append(
                {
                    "aspect": aspect_name,
                    "mentions": len(matched_scores),
                    "score": round(50.0 * (avg_s + 1.0), 1),
                    "avg_sentiment": round(avg_s, 3),
                    "positive_ratio": round(100.0 * pos_count / len(matched_scores), 1),
                    "negative_ratio": round(100.0 * neg_count / len(matched_scores), 1),
                }
            )

    aspect_results.sort(key=lambda x: x["mentions"], reverse=True)
    return aspect_results

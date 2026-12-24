"""NLP engine: Transformer sentiment analysis, TF-IDF topics, and aspect-based scores."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

STOPWORDS_TR_EN = {
    # Turkish stopwords & generic YouTube fillers
    "ve", "veya", "ya", "da", "de", "ki", "bu", "şu", "o", "bir", "bi", "ben", "sen",
    "biz", "siz", "onlar", "ama", "fakat", "lakin", "ancak", "çünkü", "için", "ile",
    "gibi", "kadar", "daha", "en", "çok", "cok", "az", "hiç", "hic", "hep", "her",
    "şey", "sey", "ne", "nasıl", "nasil", "neden", "niye", "kim", "hangi", "nerede",
    "var", "yok", "olan", "olarak", "oldu", "olmuş", "olmus", "olur", "olsun", "oluyor",
    "etmek", "ediyor", "etti", "yapmak", "yaptı", "yapan", "böyle", "boyle", "şöyle",
    "oyle", "öyle", "artık", "artik", "zaten", "sadece", "bile", "hem", "mı", "mi",
    "mu", "mü", "mısın", "misin", "değil", "degil", "bence", "gerçekten", "gercekten",
    "aynen", "yani", "işte", "iste", "falan", "filan", "şimdi", "simdi", "sonra",
    "önce", "once", "göre", "gore", "tüm", "tum", "bütün", "butun", "bazı", "bazi",
    "diğer", "diger", "kendi", "bana", "sana", "ona", "beni", "seni", "onu", "benim",
    "senin", "onun", "bizim", "sizin", "bunu", "şunu", "bunda", "burada", "orada",
    "video", "videoyu", "videoda", "videonun", "videolar", "youtube", "kanal", "abi",
    "abla", "kardeşim", "hocam", "arkadaşlar", "arkadaslar", "merhaba", "selam",
    # English stopwords
    "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "all", "can", "from", "just", "they",
    "their", "about", "there", "when", "who", "will", "would", "could", "should",
    "very", "really", "much", "more", "some", "into", "than", "then", "them", "been",
    "being", "also", "only", "here", "make", "made", "like", "dont", "cant", "its",
    "did", "does", "doing", "get", "got", "one", "two", "out", "how", "why", "too",
}

ASPECT_KEYWORDS: dict[str, list[str]] = {
    "Anlatım & Sunum": [
        "anlatım", "anlatim", "anlatmış", "anlatmis", "anlaşılır", "anlasilir",
        "akıcı", "akici", "diksiyon", "sunum", "açıklayıcı", "aciklayici",
        "sade", "net", "karmaşık", "karmasik", "karışık", "karisik", "explain",
        "explanation", "clear", "teaching", "teacher", "presenter",
    ],
    "İçerik & Bilgi": [
        "içerik", "icerik", "bilgi", "örnek", "ornek", "kod", "detay", "kalite",
        "kaliteli", "konu", "doğru", "dogru", "yanlış", "yanlis", "eksik",
        "hatalı", "hatali", "güncel", "guncel", "eski", "content", "quality",
        "info", "information", "example", "examples", "accurate", "outdated",
    ],
    "Ses & Görüntü": [
        "ses", "mikrofon", "görüntü", "goruntu", "kamera", "ışık", "isik",
        "müzik", "muzik", "cızırtı", "cizirti", "kısık", "kisik", "çözünürlük",
        "ekran", "yazı", "yazi", "audio", "sound", "mic", "microphone", "music",
        "visual", "screen", "loud", "quiet",
    ],
    "Kurgu & Akış": [
        "kurgu", "montaj", "edit", "hız", "hiz", "hızlı", "hizli", "yavaş",
        "yavas", "uzun", "kısa", "kisa", "sıkıcı", "sikici", "eğlenceli",
        "eglenceli", "akış", "akis", "reklam", "sponsor", "pace", "editing",
        "boring", "fast", "slow", "long", "short",
    ],
    "Faydalılık": [
        "faydalı", "faydali", "yararlı", "yararli", "teşekkür", "tesekkur",
        "sağol", "sagol", "emeğine", "emegine", "kurtardı", "kurtardi",
        "öğrendim", "ogrendim", "işime", "isime", "sınav", "sinav", "proje",
        "helpful", "useful", "thanks", "thank", "learned", "saved", "awesome",
    ],
}


def _normalize_label(raw_label: str) -> str:
    low = str(raw_label).strip().lower()
    if "pos" in low or low == "label_2":
        return "positive"
    if "neg" in low or low == "label_0":
        return "negative"
    if "neu" in low or low == "label_1":
        return "neutral"
    return low


class SentimentEngine:
    """Batch-capable Transformer sentiment analyzer."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str | None = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {
            int(idx): _normalize_label(lbl)
            for idx, lbl in self.model.config.id2label.items()
        }

    def predict_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        max_length: int = 160,
        progress_callback: Callable[[float], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Predict sentiment label, class probabilities, and continuous score [-1, +1]."""
        if not texts:
            return []

        results: list[dict[str, Any]] = []
        total = len(texts)

        with torch.no_grad():
            for start in range(0, total, batch_size):
                batch = texts[start : start + batch_size]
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

                for row in probs:
                    prob_map = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
                    for idx, p in enumerate(row):
                        lbl = self.id2label.get(idx, "neutral")
                        if lbl in prob_map:
                            prob_map[lbl] = float(p)

                    # Support 2-class models cleanly by mapping low-confidence predictions to neutral
                    if len(self.id2label) == 2 and max(prob_map["positive"], prob_map["negative"]) < 0.65:
                        pred_label = "neutral"
                    else:
                        pred_label = max(prob_map, key=prob_map.get)

                    continuous_score = float(prob_map["positive"] - prob_map["negative"])
                    results.append(
                        {
                            "label": pred_label,
                            "score": round(continuous_score, 4),
                            "probs": {k: round(v, 4) for k, v in prob_map.items()},
                        }
                    )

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
        stop_words=list(STOPWORDS_TR_EN),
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
        # Avoid redundant unigram if already covered by an identical/very close term
        if term in seen_terms:
            continue

        col_nonzero = tfidf_matrix[:, idx].nonzero()[0]
        if len(col_nonzero) == 0:
            continue

        scores = [analyzed_comments[i]["score"] for i in col_nonzero]
        avg_sent = float(np.mean(scores))

        topics.append(
            {
                "term": term,
                "count": int(len(col_nonzero)),
                "avg_sentiment": round(avg_sent, 3),
                "tfidf_weight": round(float(mean_tfidf[idx]), 4),
            }
        )
        seen_terms.add(term)
        if len(topics) >= top_k:
            break

    topics.sort(key=lambda x: (x["count"], x["tfidf_weight"]), reverse=True)
    return topics


def extract_aspect_scores(analyzed_comments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute sentiment breakdown across predefined video quality aspects."""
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
            score_100 = round(50.0 * (avg_s + 1.0), 1)
            aspect_results.append(
                {
                    "aspect": aspect_name,
                    "mentions": len(matched_scores),
                    "score": score_100,
                    "avg_sentiment": round(avg_s, 3),
                    "positive_ratio": round(100.0 * pos_count / len(matched_scores), 1),
                    "negative_ratio": round(100.0 * neg_count / len(matched_scores), 1),
                }
            )

    aspect_results.sort(key=lambda x: x["mentions"], reverse=True)
    return aspect_results

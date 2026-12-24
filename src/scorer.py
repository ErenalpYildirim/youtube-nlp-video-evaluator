"""Multi-dimensional video evaluation, scoring engine, and end-to-end pipeline."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from src.fetcher import (
    extract_video_id,
    fetch_comments,
    fetch_video_metadata,
    load_cached_analysis,
    save_cached_analysis,
)
from src.nlp_engine import (
    DEFAULT_MODEL_NAME,
    SentimentEngine,
    extract_aspect_scores,
    extract_topics_with_sentiment,
)
from src.preprocess import preprocess_comments


def _format_seconds(total_seconds: int) -> str:
    hours, rem = divmod(total_seconds, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hours}:{mins:02d}:{secs:02d}" if hours > 0 else f"{mins:02d}:{secs:02d}"


def _aggregate_timestamps(
    analyzed_comments: list[dict[str, Any]], bucket_seconds: int = 5, top_k: int = 6
) -> list[dict[str, Any]]:
    """Cluster nearby timestamps (within bucket_seconds) and compute sentiment per moment."""
    buckets: dict[int, list[tuple[int, float]]] = {}

    for comment in analyzed_comments:
        for _, secs in comment.get("timestamps", []):
            bucket_key = (secs // bucket_seconds) * bucket_seconds
            buckets.setdefault(bucket_key, []).append((secs, comment["score"]))

    moments: list[dict[str, Any]] = []
    for _, entries in buckets.items():
        rep_seconds = int(round(float(np.median([e[0] for e in entries]))))
        avg_sent = float(np.mean([e[1] for e in entries]))
        moments.append(
            {
                "time": _format_seconds(rep_seconds),
                "seconds": rep_seconds,
                "mentions": len(entries),
                "avg_sentiment": round(avg_sent, 3),
            }
        )

    moments.sort(key=lambda x: (x["mentions"], abs(x["avg_sentiment"])), reverse=True)
    return moments[:top_k]


def _determine_verdict(
    overall_score: float, polarization: float, valid_count: int
) -> str:
    if valid_count == 0:
        return "Yetersiz Veri"
    if valid_count < 10:
        return "Yetersiz Yorum (Ön Değerlendirme)"
    if polarization >= 0.56 and 40.0 <= overall_score <= 68.0:
        return "Kutuplaşmış / Tartışmalı İçerik"
    if overall_score >= 80.0:
        return "Yüksek Memnuniyet"
    if overall_score >= 65.0:
        return "Genel Olarak Olumlu"
    if overall_score >= 45.0:
        return "Dengeli / Nötr"
    return "Düşük Memnuniyet"


def _build_summary_bullets(
    evaluation: dict[str, Any],
    stats: dict[str, Any],
    aspects: list[dict[str, Any]],
    topics: list[dict[str, Any]],
) -> list[str]:
    """Generate concise Turkish explanation bullets for why the video got its score."""
    bullets: list[str] = []
    dist = evaluation["distribution"]
    score = evaluation["overall_score"]
    verdict = evaluation["verdict"]

    bullets.append(
        f"Video, {stats['valid_comments']} geçerli yorum üzerinden **{score:.1f}/100** puan ile "
        f"**{verdict}** kategorisinde değerlendirildi "
        f"(%{dist['positive']:.1f} pozitif, %{dist['neutral']:.1f} nötr, %{dist['negative']:.1f} negatif)."
    )

    if evaluation["polarization_index"] >= 0.50:
        bullets.append(
            f"İzleyiciler arasında belirgin bir görüş ayrılığı gözlemlendi "
            f"(Kutuplaşma Endeksi: {evaluation['polarization_index']:.2f})."
        )

    if aspects:
        best_aspect = max(aspects, key=lambda x: x["score"])
        worst_aspect = min(aspects, key=lambda x: x["score"])
        bullets.append(
            f"En yüksek memnuniyet **{best_aspect['aspect']}** ({best_aspect['score']:.1f}/100, "
            f"{best_aspect['mentions']} yorum) boyutunda görüldü."
        )
        if worst_aspect["aspect"] != best_aspect["aspect"] and worst_aspect["score"] < 60.0:
            bullets.append(
                f"Geliştirilebilecek alan olarak **{worst_aspect['aspect']}** "
                f"({worst_aspect['score']:.1f}/100, {worst_aspect['mentions']} yorum) öne çıktı."
            )
    elif topics:
        top_terms = ", ".join(t["term"] for t in topics[:4])
        bullets.append(f"Yorumlarda en sık öne çıkan kavramlar: **{top_terms}**.")

    if stats["spam_filtered"] > 0 or stats["toxic_count"] > 0:
        bullets.append(
            f"Topluluk Sağlığı **{evaluation['community_health_score']:.1f}/100** "
            f"({stats['spam_filtered']} spam filtrelendi, {stats['toxic_count']} toksik yorum tespit edildi)."
        )

    return bullets


def compute_video_evaluation(
    video_meta: dict[str, Any],
    prep_result: dict[str, Any],
    analyzed_comments: list[dict[str, Any]],
    model_name: str = DEFAULT_MODEL_NAME,
) -> dict[str, Any]:
    """Combine NLP outputs into the unified video evaluation JSON contract."""
    total_fetched = prep_result["total_fetched"]
    spam_filtered = prep_result["spam_filtered"]
    toxic_count = prep_result["toxic_count"]
    n_valid = len(analyzed_comments)

    if n_valid == 0:
        empty_eval = {
            "overall_score": 0.0,
            "sentiment_score": 0.0,
            "community_health_score": 0.0,
            "polarization_index": 0.0,
            "confidence_level": "Yetersiz",
            "verdict": "Yetersiz Veri",
            "distribution": {"positive": 0.0, "neutral": 0.0, "negative": 0.0},
            "summary_bullets": ["Analiz edilebilir geçerli yorum bulunamadı."],
        }
        return {
            "video": video_meta,
            "model_name": model_name,
            "stats": {
                "total_fetched": total_fetched,
                "valid_comments": 0,
                "spam_filtered": spam_filtered,
                "toxic_count": toxic_count,
            },
            "evaluation": empty_eval,
            "aspects": [],
            "topics": [],
            "timestamps": [],
            "highlights": {"top_positive": [], "top_negative": [], "top_liked": []},
            "comments": [],
        }

    # 1. Sentiment distribution
    pos_n = sum(1 for c in analyzed_comments if c["label"] == "positive")
    neu_n = sum(1 for c in analyzed_comments if c["label"] == "neutral")
    neg_n = sum(1 for c in analyzed_comments if c["label"] == "negative")

    p_pos = pos_n / n_valid
    p_neu = neu_n / n_valid
    p_neg = neg_n / n_valid

    # 2. Like-weighted sentiment average (excluding toxic outliers from quality mean if possible)
    scoring_pool = [c for c in analyzed_comments if not c.get("is_toxic")] or analyzed_comments
    weights = np.array([1.0 + math.log1p(max(0, c["likes"])) for c in scoring_pool], dtype=float)
    scores = np.array([c["score"] for c in scoring_pool], dtype=float)
    weighted_mean = float(np.sum(weights * scores) / np.sum(weights))

    # 3. Bayesian confidence smoothing toward neutral (0.0) when comment count is small
    prior_m = 25.0
    smoothed_sentiment = (len(scoring_pool) / (len(scoring_pool) + prior_m)) * weighted_mean
    sentiment_score = float(np.clip(50.0 * (smoothed_sentiment + 1.0), 0.0, 100.0))

    # 4. Community health score (penalizing spam and toxicity)
    denom = max(1, total_fetched)
    health_ratio = 1.0 - ((spam_filtered + 2.0 * toxic_count) / denom)
    community_health_score = float(np.clip(100.0 * health_ratio, 0.0, 100.0))

    # 5. Polarization index in [0, 1]
    polarization_index = round(float(2.0 * min(p_pos, p_neg)), 3)

    # 6. Overall video score (0-100)
    overall_score = float(np.clip(0.85 * sentiment_score + 0.15 * community_health_score, 0.0, 100.0))

    confidence_level = (
        "Düşük" if n_valid < 15 else ("Orta" if n_valid < 50 else "Yüksek")
    )
    verdict = _determine_verdict(overall_score, polarization_index, n_valid)

    # 7. Topics, aspects, timestamps, and highlights
    topics = extract_topics_with_sentiment(analyzed_comments, top_k=12)
    aspects = extract_aspect_scores(analyzed_comments)
    timestamps = _aggregate_timestamps(analyzed_comments, bucket_seconds=5, top_k=6)

    def _to_highlight(c: dict[str, Any]) -> dict[str, Any]:
        return {
            "text": c["text"],
            "likes": c["likes"],
            "score": c["score"],
            "label": c["label"],
            "date": c.get("date"),
        }

    top_positive = [
        _to_highlight(c)
        for c in sorted(
            [c for c in analyzed_comments if c["label"] == "positive"],
            key=lambda x: (x["score"], math.log1p(x["likes"])),
            reverse=True,
        )[:5]
    ]
    top_negative = [
        _to_highlight(c)
        for c in sorted(
            [c for c in analyzed_comments if c["label"] == "negative"],
            key=lambda x: (x["score"], -math.log1p(x["likes"])),
        )[:5]
    ]
    top_liked = [
        _to_highlight(c)
        for c in sorted(analyzed_comments, key=lambda x: x["likes"], reverse=True)[:5]
    ]

    stats = {
        "total_fetched": total_fetched,
        "valid_comments": n_valid,
        "spam_filtered": spam_filtered,
        "toxic_count": toxic_count,
    }
    evaluation = {
        "overall_score": round(overall_score, 1),
        "sentiment_score": round(sentiment_score, 1),
        "community_health_score": round(community_health_score, 1),
        "polarization_index": polarization_index,
        "confidence_level": confidence_level,
        "verdict": verdict,
        "distribution": {
            "positive": round(p_pos * 100.0, 1),
            "neutral": round(p_neu * 100.0, 1),
            "negative": round(p_neg * 100.0, 1),
        },
    }
    evaluation["summary_bullets"] = _build_summary_bullets(
        evaluation, stats, aspects, topics
    )

    serialized_comments = [
        {
            "text": c["text"],
            "likes": c["likes"],
            "label": c["label"],
            "score": c["score"],
            "date": c.get("date"),
            "is_toxic": c.get("is_toxic", False),
        }
        for c in analyzed_comments
    ]

    return {
        "video": video_meta,
        "model_name": model_name,
        "stats": stats,
        "evaluation": evaluation,
        "aspects": aspects,
        "topics": topics,
        "timestamps": timestamps,
        "highlights": {
            "top_positive": top_positive,
            "top_negative": top_negative,
            "top_liked": top_liked,
        },
        "comments": serialized_comments,
    }


def analyze_youtube_video(
    url_or_id: str,
    max_comments: int = 150,
    sort_by: str = "popular",
    use_cache: bool = True,
    engine: SentimentEngine | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Run the full end-to-end YouTube comment analysis and video evaluation pipeline."""
    video_id = extract_video_id(url_or_id)

    if use_cache:
        cached = load_cached_analysis(video_id)
        if cached is not None:
            if progress_callback:
                progress_callback(1.0, "Önbellekten yüklendi.")
            return cached

    if progress_callback:
        progress_callback(0.10, "Video meta verileri alınıyor...")
    video_meta = fetch_video_metadata(video_id)

    if progress_callback:
        progress_callback(0.22, f"En fazla {max_comments} yorum çekiliyor...")
    raw_comments = fetch_comments(video_id, max_comments=max_comments, sort_by=sort_by)

    if not raw_comments:
        raise RuntimeError(
            "Bu videoda analiz edilecek yorum bulunamadı (yorumlar kapalı veya henüz yorum yok)."
        )

    if progress_callback:
        progress_callback(0.40, "Yorumlar temizleniyor, spam ve zaman damgaları ayrıştırılıyor...")
    prep = preprocess_comments(raw_comments)
    valid_comments = prep["valid_comments"]

    if progress_callback:
        progress_callback(0.50, "Transformer duygu analizi modeli çalıştırılıyor...")
    active_engine = engine or SentimentEngine(DEFAULT_MODEL_NAME)

    def _model_progress(frac: float) -> None:
        if progress_callback:
            progress_callback(0.50 + 0.38 * frac, "Yorumların duygu analizi yapılıyor...")

    preds = active_engine.predict_batch(
        [c["clean_text"] for c in valid_comments],
        batch_size=32,
        progress_callback=_model_progress,
    )

    analyzed_comments = []
    for comment, pred in zip(valid_comments, preds):
        merged = dict(comment)
        merged["label"] = pred["label"]
        merged["score"] = pred["score"]
        merged["probs"] = pred["probs"]
        analyzed_comments.append(merged)

    if progress_callback:
        progress_callback(0.92, "Konular çıkarılıyor ve video değerlendirme skoru hesaplanıyor...")

    result = compute_video_evaluation(
        video_meta=video_meta,
        prep_result=prep,
        analyzed_comments=analyzed_comments,
        model_name=active_engine.model_name,
    )

    save_cached_analysis(video_id, result)

    if progress_callback:
        progress_callback(1.0, "Analiz tamamlandı!")

    return result

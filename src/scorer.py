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


def _determine_verdict(overall_score: float, polarization: float, valid_count: int) -> str:
    if valid_count == 0:
        return "Insufficient Data"
    if valid_count < 10:
        return "Low Sample (Preliminary)"
    if polarization >= 0.56 and 40.0 <= overall_score <= 68.0:
        return "Polarized / Controversial"
    if overall_score >= 80.0:
        return "Highly Recommended"
    if overall_score >= 65.0:
        return "Generally Positive"
    if overall_score >= 45.0:
        return "Mixed / Neutral"
    return "Low Satisfaction"


def _build_summary_bullets(
    evaluation: dict[str, Any],
    stats: dict[str, Any],
    aspects: list[dict[str, Any]],
    topics: list[dict[str, Any]],
) -> list[str]:
    """Generate concise English explanation bullets for the video scorecard."""
    bullets: list[str] = []
    dist = evaluation["distribution"]
    score = evaluation["overall_score"]
    verdict = evaluation["verdict"]

    bullets.append(
        f"Evaluated across {stats['valid_comments']} valid viewer comments with an overall score of "
        f"**{score:.1f}/100 ({verdict})** — {dist['positive']:.1f}% positive, "
        f"{dist['neutral']:.1f}% neutral, and {dist['negative']:.1f}% negative."
    )

    if evaluation["polarization_index"] >= 0.50:
        bullets.append(
            f"Strong audience disagreement detected "
            f"(Polarization Index: {evaluation['polarization_index']:.2f})."
        )

    if aspects:
        best_aspect = max(aspects, key=lambda x: x["score"])
        worst_aspect = min(aspects, key=lambda x: x["score"])
        bullets.append(
            f"Highest viewer satisfaction observed in **{best_aspect['aspect']}** "
            f"({best_aspect['score']:.1f}/100 across {best_aspect['mentions']} mentions)."
        )
        if worst_aspect["aspect"] != best_aspect["aspect"] and worst_aspect["score"] < 60.0:
            bullets.append(
                f"Primary area for improvement: **{worst_aspect['aspect']}** "
                f"({worst_aspect['score']:.1f}/100 across {worst_aspect['mentions']} mentions)."
            )
    elif topics:
        top_terms = ", ".join(t["term"] for t in topics[:4])
        bullets.append(f"Most frequently discussed concepts: **{top_terms}**.")

    if stats["spam_filtered"] > 0 or stats["toxic_count"] > 0:
        bullets.append(
            f"Community Health rated **{evaluation['community_health_score']:.1f}/100** "
            f"({stats['spam_filtered']} spam filtered, {stats['toxic_count']} toxic comments flagged)."
        )

    return bullets


def compute_video_evaluation(
    video_meta: dict[str, Any],
    prep_result: dict[str, Any],
    analyzed_comments: list[dict[str, Any]],
    model_name: str = "Fine-Tuned XLM-RoBERTa (EN + TR)",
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
            "confidence_level": "Insufficient",
            "verdict": "Insufficient Data",
            "distribution": {"positive": 0.0, "neutral": 0.0, "negative": 0.0},
            "summary_bullets": ["No valid comments available for evaluation."],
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

    # 2. Like-weighted sentiment average (excluding toxic outliers from quality mean)
    scoring_pool = [c for c in analyzed_comments if not c.get("is_toxic")] or analyzed_comments
    weights = np.array([1.0 + math.log1p(max(0, c["likes"])) for c in scoring_pool], dtype=float)
    scores = np.array([c["score"] for c in scoring_pool], dtype=float)
    weighted_mean = float(np.sum(weights * scores) / np.sum(weights))

    # 3. Bayesian confidence smoothing toward neutral (0.0)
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

    confidence_level = "Low" if n_valid < 15 else ("Medium" if n_valid < 50 else "High")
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
    evaluation["summary_bullets"] = _build_summary_bullets(evaluation, stats, aspects, topics)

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
    model_key: str = "finetuned_distilroberta",
    engine: SentimentEngine | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Run the full end-to-end YouTube comment analysis and video evaluation pipeline."""
    video_id = extract_video_id(url_or_id)
    cache_key = f"{video_id}_{model_key}"

    if use_cache:
        cached = load_cached_analysis(cache_key)
        if cached is not None:
            if progress_callback:
                progress_callback(1.0, "Loaded from local cache.")
            return cached

    if progress_callback:
        progress_callback(0.10, "Fetching video metadata...")
    video_meta = fetch_video_metadata(video_id)

    if progress_callback:
        progress_callback(0.22, f"Fetching up to {max_comments} top-level comments...")
    raw_comments = fetch_comments(video_id, max_comments=max_comments, sort_by=sort_by)

    if not raw_comments:
        raise RuntimeError(
            "No comments found for this video (comments may be disabled or empty)."
        )

    if progress_callback:
        progress_callback(0.40, "Cleaning text, extracting timestamps, and filtering spam...")
    prep = preprocess_comments(raw_comments)
    valid_comments = prep["valid_comments"]

    if progress_callback:
        progress_callback(0.50, "Running trained NLP sentiment model...")
    active_engine = engine or SentimentEngine(model_key=model_key)

    def _model_progress(frac: float) -> None:
        if progress_callback:
            progress_callback(0.50 + 0.38 * frac, f"Analyzing sentiment ({active_engine.model_name})...")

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
        progress_callback(0.92, "Extracting topics, aspects, and computing video score...")

    result = compute_video_evaluation(
        video_meta=video_meta,
        prep_result=prep,
        analyzed_comments=analyzed_comments,
        model_name=active_engine.model_name,
    )

    save_cached_analysis(cache_key, result)

    if progress_callback:
        progress_callback(1.0, "Analysis complete!")

    return result

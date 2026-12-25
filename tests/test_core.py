"""Unit tests for fetcher parsing, preprocessing, and video scoring engine."""

from __future__ import annotations

import pytest

from src.fetcher import _parse_like_count, extract_video_id
from src.preprocess import extract_timestamps, preprocess_comments
from src.scorer import compute_video_evaluation


def test_extract_video_id_variants():
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=42") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    with pytest.raises(ValueError):
        extract_video_id("https://example.com/not-youtube")


def test_parse_like_count():
    assert _parse_like_count(150) == 150
    assert _parse_like_count("1.2K") == 1200
    assert _parse_like_count("3,4 B") == 3400
    assert _parse_like_count("2M") == 2_000_000
    assert _parse_like_count(None) == 0


def test_extract_timestamps():
    ts = extract_timestamps("04:15'teki örnek harika ama 1:02:30 kısmında ses kısık")
    assert ts == [("04:15", 255), ("1:02:30", 3750)]


def test_preprocess_filters_spam_and_tracks_toxicity():
    raw = [
        {"text": "Hocam anlatım harika olmuş!", "likes": 20, "date": "2026-12-20"},
        {"text": "Kanalıma abone ol karşılıklı abone olalım!", "likes": 0, "date": "2026-12-20"},
        {"text": "Bu ne kadar saçmalık ve rezil bir video", "likes": 1, "date": "2026-12-21"},
        {"text": "   ", "likes": 0, "date": "2026-12-21"},
    ]
    res = preprocess_comments(raw)
    assert res["total_fetched"] == 4
    assert res["spam_filtered"] == 2
    assert res["toxic_count"] == 1
    assert len(res["valid_comments"]) == 2


def test_scoring_polarized_and_empty_edge_cases():
    meta = {"id": "abc12345678", "url": "https://www.youtube.com/watch?v=abc12345678", "title": "Test", "channel": "Ch"}

    empty = compute_video_evaluation(
        meta, {"total_fetched": 0, "spam_filtered": 0, "toxic_count": 0}, []
    )
    assert empty["evaluation"]["overall_score"] == 0.0
    assert empty["evaluation"]["verdict"] == "Insufficient Data"

    # Polarized comments (50% pos, 50% neg)
    analyzed = []
    for i in range(20):
        analyzed.append(
            {
                "text": "Harika bir anlatım çok beğendim",
                "tfidf_text": "harika anlatım beğendim",
                "likes": 5,
                "label": "positive",
                "score": 0.85,
                "date": "2026-12-20",
                "timestamps": [],
                "is_toxic": False,
            }
        )
        analyzed.append(
            {
                "text": "Ses kalitesi çok kötü hiç beğenmedim",
                "tfidf_text": "ses kalitesi kötü beğenmedim",
                "likes": 5,
                "label": "negative",
                "score": -0.85,
                "date": "2026-12-20",
                "timestamps": [],
                "is_toxic": False,
            }
        )

    pol = compute_video_evaluation(
        meta, {"total_fetched": 40, "spam_filtered": 0, "toxic_count": 0}, analyzed
    )
    assert pol["evaluation"]["polarization_index"] == 1.0
    assert "Polarized" in pol["evaluation"]["verdict"]

"""Shared JSON output contract and mock data in English."""

MOCK_ANALYSIS_RESULT = {
    "video": {
        "id": "aircAruvnKk",
        "url": "https://www.youtube.com/watch?v=aircAruvnKk",
        "title": "But what is a neural network? | Deep learning chapter 1",
        "channel": "3Blue1Brown",
        "thumbnail": "https://img.youtube.com/vi/aircAruvnKk/hqdefault.jpg",
    },
    "model_name": "Fine-Tuned XLM-RoBERTa (EN + TR)",
    "stats": {
        "total_fetched": 200,
        "valid_comments": 186,
        "spam_filtered": 14,
        "toxic_count": 3,
    },
    "evaluation": {
        "overall_score": 83.6,
        "sentiment_score": 82.5,
        "community_health_score": 90.0,
        "polarization_index": 0.21,
        "confidence_level": "High",
        "verdict": "Highly Recommended",
        "distribution": {
            "positive": 71.5,
            "neutral": 18.0,
            "negative": 10.5,
        },
        "summary_bullets": [
            "Evaluated across 186 valid viewer comments with an overall score of **83.6/100 (Highly Recommended)** — 71.5% positive, 18.0% neutral, and 10.5% negative.",
            "Highest viewer satisfaction observed in **Explanation & Clarity** (91.2/100 across 34 mentions).",
            "Community Health rated **90.0/100** (14 spam filtered, 3 toxic comments flagged).",
        ],
    },
    "aspects": [
        {"aspect": "Explanation & Clarity", "mentions": 34, "score": 91.2, "avg_sentiment": 0.82, "positive_ratio": 88.2, "negative_ratio": 5.9},
        {"aspect": "Audio & Visuals", "mentions": 27, "score": 89.5, "avg_sentiment": 0.79, "positive_ratio": 85.2, "negative_ratio": 3.7},
        {"aspect": "Usefulness & Value", "mentions": 24, "score": 86.0, "avg_sentiment": 0.72, "positive_ratio": 83.3, "negative_ratio": 8.3},
        {"aspect": "Content & Accuracy", "mentions": 19, "score": 81.4, "avg_sentiment": 0.63, "positive_ratio": 78.9, "negative_ratio": 10.5},
        {"aspect": "Pacing & Editing", "mentions": 12, "score": 74.5, "avg_sentiment": 0.49, "positive_ratio": 66.7, "negative_ratio": 16.7},
    ],
    "topics": [
        {"term": "neural network", "count": 31, "avg_sentiment": 0.76},
        {"term": "visualizations", "count": 24, "avg_sentiment": 0.88},
        {"term": "intuition", "count": 19, "avg_sentiment": 0.84},
        {"term": "backpropagation", "count": 15, "avg_sentiment": 0.42},
        {"term": "pacing", "count": 9, "avg_sentiment": 0.31},
    ],
    "timestamps": [
        {"time": "04:15", "seconds": 255, "mentions": 8, "avg_sentiment": 0.84},
        {"time": "12:40", "seconds": 760, "mentions": 5, "avg_sentiment": 0.68},
    ],
    "highlights": {
        "top_positive": [
            {
                "text": "Best explanation of neural networks on the entire internet, thank you so much!",
                "likes": 420,
                "score": 0.96,
                "label": "positive",
            },
            {
                "text": "At 04:15 that intuition completely blew my mind, brilliant teaching.",
                "likes": 185,
                "score": 0.93,
                "label": "positive",
            },
        ],
        "top_negative": [
            {
                "text": "I felt the transition around 12:40 moved a bit fast for beginners.",
                "likes": 12,
                "score": -0.64,
                "label": "negative",
            },
        ],
        "top_liked": [
            {
                "text": "Best explanation of neural networks on the entire internet, thank you so much!",
                "likes": 420,
                "score": 0.96,
                "label": "positive",
            },
        ],
    },
    "comments": [
        {
            "text": "Best explanation of neural networks on the entire internet, thank you so much!",
            "likes": 420,
            "label": "positive",
            "score": 0.96,
            "date": "2026-12-20",
        },
        {
            "text": "Does anyone have a link to the accompanying notebook?",
            "likes": 9,
            "label": "neutral",
            "score": 0.02,
            "date": "2026-12-21",
        },
        {
            "text": "I felt the transition around 12:40 moved a bit fast for beginners.",
            "likes": 12,
            "label": "negative",
            "score": -0.64,
            "date": "2026-12-22",
        },
    ],
}

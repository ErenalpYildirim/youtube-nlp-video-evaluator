"""Shared JSON output contract and mock data for parallel UI/NLP development."""

MOCK_ANALYSIS_RESULT = {
    "video": {
        "id": "dQw4w9WgXcQ",
        "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "title": "Python ile Sıfırdan Doğal Dil İşleme (NLP) Eğitimi",
        "channel": "Örnek Teknoloji Kanalı",
        "thumbnail": "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
    },
    "stats": {
        "total_fetched": 300,
        "valid_comments": 274,
        "spam_filtered": 26,
        "toxic_count": 7,
    },
    "evaluation": {
        "overall_score": 82.4,
        "sentiment_score": 84.1,
        "community_health_score": 86.7,
        "polarization_index": 0.24,
        "confidence_level": "Yüksek",
        "verdict": "Yüksek Memnuniyet",
        "distribution": {
            "positive": 68.2,
            "neutral": 19.7,
            "negative": 12.1,
        },
        "summary_bullets": [
            "Video, 274 geçerli yorum üzerinden **82.4/100** puan ile **Yüksek Memnuniyet** kategorisinde değerlendirildi (%68.2 pozitif, %19.7 nötr, %12.1 negatif).",
            "En yüksek memnuniyet **Anlatım & Sunum** (91.5/100, 42 yorum) boyutunda görüldü.",
            "Geliştirilebilecek alan olarak **Ses & Görüntü** (44.0/100, 16 yorum) öne çıktı.",
            "Topluluk Sağlığı **86.7/100** (26 spam filtrelendi, 7 toksik yorum tespit edildi).",
        ],
    },
    "aspects": [
        {"aspect": "Anlatım & Sunum", "mentions": 42, "score": 91.5, "avg_sentiment": 0.83, "positive_ratio": 88.1, "negative_ratio": 4.8},
        {"aspect": "Faydalılık", "mentions": 38, "score": 89.0, "avg_sentiment": 0.78, "positive_ratio": 86.8, "negative_ratio": 5.3},
        {"aspect": "İçerik & Bilgi", "mentions": 31, "score": 84.5, "avg_sentiment": 0.69, "positive_ratio": 80.6, "negative_ratio": 9.7},
        {"aspect": "Kurgu & Akış", "mentions": 18, "score": 68.0, "avg_sentiment": 0.36, "positive_ratio": 61.1, "negative_ratio": 22.2},
        {"aspect": "Ses & Görüntü", "mentions": 16, "score": 44.0, "avg_sentiment": -0.12, "positive_ratio": 31.3, "negative_ratio": 56.3},
    ],
    "topics": [
        {"term": "anlatım", "count": 42, "avg_sentiment": 0.86},
        {"term": "örnek proje", "count": 29, "avg_sentiment": 0.79},
        {"term": "ses kalitesi", "count": 16, "avg_sentiment": -0.34},
        {"term": "kaynak kod", "count": 21, "avg_sentiment": 0.65},
        {"term": "hız", "count": 13, "avg_sentiment": -0.18},
    ],
    "timestamps": [
        {"time": "04:15", "seconds": 255, "mentions": 9, "avg_sentiment": 0.82},
        {"time": "12:40", "seconds": 760, "mentions": 6, "avg_sentiment": 0.61},
        {"time": "18:05", "seconds": 1085, "mentions": 4, "avg_sentiment": -0.25},
    ],
    "highlights": {
        "top_positive": [
            {
                "text": "Hocam emeğinize sağlık, internetteki en anlaşılır NLP anlatımı olmuş!",
                "likes": 148,
                "score": 0.96,
                "label": "positive",
            },
            {
                "text": "04:15'teki örnekle konuyu ilk kez gerçekten kavradım, çok teşekkürler.",
                "likes": 84,
                "score": 0.93,
                "label": "positive",
            },
        ],
        "top_negative": [
            {
                "text": "İçerik güzel ama mikrofon sesi biraz kısık kalmış, kulaklıkla zor duydum.",
                "likes": 19,
                "score": -0.78,
                "label": "negative",
            },
            {
                "text": "18:05'te kodu çok hızlı geçtiniz, takip etmekte zorlandım.",
                "likes": 11,
                "score": -0.69,
                "label": "negative",
            },
        ],
        "top_liked": [
            {
                "text": "Sınavdan bir gece önce kurtarıcı oldu, devamını bekliyoruz!",
                "likes": 312,
                "score": 0.91,
                "label": "positive",
            },
            {
                "text": "Hocam emeğinize sağlık, internetteki en anlaşılır NLP anlatımı olmuş!",
                "likes": 148,
                "score": 0.96,
                "label": "positive",
            },
        ],
    },
    "comments": [
        {
            "text": "Hocam emeğinize sağlık, internetteki en anlaşılır NLP anlatımı olmuş!",
            "likes": 148,
            "label": "positive",
            "score": 0.96,
            "date": "2026-12-20",
        },
        {
            "text": "İçerik güzel ama mikrofon sesi biraz kısık kalmış, kulaklıkla zor duydum.",
            "likes": 19,
            "label": "negative",
            "score": -0.78,
            "date": "2026-12-21",
        },
        {
            "text": "Kullanılan veri setinin linkini açıklamada bulamadım, paylaşabilir misiniz?",
            "likes": 7,
            "label": "neutral",
            "score": 0.04,
            "date": "2026-12-22",
        },
    ],
}

# YouTube NLP Video Evaluator

**Doğal Dil İşleme (NLP) Tabanlı YouTube Yorum Analizi ve Video Değerlendirme Sistemi**

Bu proje, YouTube videolarındaki izleyici yorumlarını Doğal Dil İşleme teknikleriyle analiz ederek videoları çok boyutlu bir **Değerlendirme Karnesi (0–100)** ile puanlayan etkileşimli bir sistemdir.

## Temel Özellikler
- **YouTube Yorum ve Meta Veri Toplama:** Video URL'sinden başlık, kanal, kapak görseli ve yorumların otomatik çekilmesi + yerel önbellekleme.
- **Akıllı Ön İşleme:** HTML/URL temizliği, emoji işleme, zaman damgası (`mm:ss`) çıkarımı ve kural tabanlı spam filtresi.
- **Transformer Tabanlı Duygu Analizi:** `cardiffnlp/twitter-xlm-roberta-base-sentiment` (çok dilli, 3 sınıf: Pozitif / Nötr / Negatif).
- **Konu & Yön Bazlı Analiz:** TF-IDF (1–2 gram) ile öne çıkan kavramların ve her kavramın ortalama duygu skorunun çıkarılması.
- **Çok Boyutlu Video Skorlama Motoru (0–100):** Beğeni ağırlıklandırması ($\ln(1+\text{beğeni})$), Bayesian örneklem güven düzeltmesi, kutuplaşma (tartışma) tespiti ve Topluluk Sağlığı metriği.
- **İnteraktif Dashboard:** Streamlit + Plotly ile canlı grafikler, öne çıkan yorumlar, zaman damgalı video anları ve CSV/JSON dışa aktarım.

## Proje Yapısı
```text
youtube-nlp-video-evaluator/
├── app.py                  # Streamlit arayüzü
├── src/
│   ├── fetcher.py          # YouTube yorum/meta veri çekici ve önbellek
│   ├── preprocess.py       # Metin temizleme, zaman damgası ve spam filtresi
│   ├── nlp_engine.py       # Duygu analizi, anahtar kelime ve toksisite
│   ├── scorer.py           # 0-100 video değerlendirme motoru
│   └── mock_data.py        # Ortak JSON sözleşmesi ve örnek veri
├── eval/                   # Baseline vs. Transformer değerlendirme betikleri
├── cache/                  # Önbelleğe alınmış analiz sonuçları
├── PROJE_PLANI.md          # 24 saatlik 2 kişilik çalışma planı
└── requirements.txt
```

## Kurulum (Python 3.12 Önerilir)

```powershell
# 1. Sanal ortam oluştur (Windows)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Bağımlılıkları yükle
pip install -r requirements.txt

# 3. Uygulamayı başlat
streamlit run app.py
```

> **Not:** İsteğe bağlı olarak YouTube Data API v3 kullanmak için proje kökünde `.env` dosyası oluşturup `YOUTUBE_API_KEY=...` ekleyebilirsiniz. API anahtarı yoksa sistem `youtube-comment-downloader` ile doğrudan çalışır.

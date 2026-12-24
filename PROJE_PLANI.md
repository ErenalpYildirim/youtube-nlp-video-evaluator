# 24 Saatlik Hızlı Teslim Planı (2 Kişilik Ekip)
## Doğal Dil İşleme Tabanlı YouTube Yorum Analizi ve Video Değerlendirme Sistemi

> **Hedef:** Yarına kadar çalışan, görsel olarak etkileyici, bilimsel değerlendirme metrikleri olan ve sunuma hazır eksiksiz bir NLP projesi teslim etmek.  
> **Ekip:** 2 Kişi (**Kişi A: Veri & NLP Motoru** | **Kişi B: Arayüz, Entegrasyon & Rapor/Sunum**)  
> **Toplam Aktif Çalışma:** ~12–13 saat (paralel çalışmayla **~25 adam-saatlik** iş çıkarılır).

---

## 1. Zaman Kurtaran Kritik Kararlar (Hayatta Kalma Kuralları)

24 saat içinde projeyi patlatmadan bitirmek için şu kısıtları baştan kilitleyin:

| ❌ YAPMA (Zaman Tuzağı) | ✅ BUNU YAP (Hızlı ve Etkili) |
| :--- | :--- |
| Sıfırdan Transformer eğitmek / uzun fine-tuning | Hazır güçlü model kullan: `cardiffnlp/twitter-xlm-roberta-base-sentiment` (TR+EN, 3 sınıf: Poz/Nötr/Neg) veya `savasy/bert-base-turkish-sentiment-cased` |
| FastAPI + React + PostgreSQL ayrı mimari | Tek parça **Streamlit + Plotly + yerel JSON/SQLite önbellek** |
| BERTopic + UMAP + HDBSCAN bağımlılık hatalarıyla uğraşmak | **TF-IDF (1–2 gram)** veya **KeyBERT** ile hızlı anahtar konu çıkarımı |
| Binlerce yorumu analiz etmeye çalışmak | Video başına en alakalı/popüler **200–500 yorum** limiti koy (CPU'da ~10–25 sn) |
| Google Cloud API onayı beklemek / kota sorunu | Birincil: **YouTube Data API v3**; sorun çıkarsa anında yedek: `youtube-comment-downloader` (API anahtarı gerektirmez!) |
| Değerlendirme metriği olmadan teslim etmek | **100 gerçek YouTube yorumunu** (50'şer paylaşarak 20 dk'da) etiketleyip **Baseline (TF-IDF + LogReg) vs. Transformer** F1 kıyaslaması yap |

---

## 2. Minimal ve Temiz Proje Yapısı

```text
youtube-yorum-analizi/
├── app.py                  # [Kişi B] Streamlit ana arayüzü
├── src/
│   ├── fetcher.py          # [Kişi A] YouTube meta veri + yorum çekici + önbellek
│   ├── preprocess.py       # [Kişi A] Temizleme, zaman damgası çıkarma, spam filtresi
│   ├── nlp_engine.py       # [Kişi A] Duygu analizi + anahtar kelime + toksisite
│   ├── scorer.py           # [Kişi A] 0-100 ağırlıklı video değerlendirme motoru
│   └── mock_data.py        # [Ortak] Kişi B'nin paralel UI geliştirmesi için örnek JSON
├── eval/
│   └── evaluate_models.py  # [Kişi A] 100 yorumda Baseline vs Transformer kıyaslaması
├── cache/                  # Analiz edilen demo videoların JSON kayıtları
├── requirements.txt
└── README.md
```

---

## 3. Saat Saat Paralel Çalışma Takvimi

```mermaid
flowchart LR
    B1["12:30-13:30\nOrtak Kurulum\n(1 sa)"] --> B2A["13:30-16:00\nKişi A: Veri + Ön İşleme\n(2.5 sa)"]
    B1 --> B2B["13:30-16:00\nKişi B: Mock UI İskeleti\n(2.5 sa)"]
    B2A --> B3A["16:00-19:00\nKişi A: NLP + Skorlama\n(3 sa)"]
    B2B --> B3B["16:00-19:00\nKişi B: Grafikler + Kartlar\n(3 sa)"]
    B3A --> B4["19:00-20:00\nEntegrasyon\n(1 sa)"]
    B3B --> B4
    B4 --> B5A["20:00-22:30\nKişi A: 100 Yorum Test\n& Kalibrasyon (2.5 sa)"]
    B4 --> B5B["20:00-22:30\nKişi B: Hata Yönetimi\n& Demo Cache (2.5 sa)"]
    B5A --> B6["22:30-01:00\nRapor + README + Sunum\n(2.5 sa)"]
    B5B --> B6
    B6 --> B7["Yarın 08:30-10:00\nFinal Test & Prova\n(1.5 sa)"]
```

### Blok 1: Ortak Kurulum ve Veri Sözleşmesi *(12:30 – 13:30 | 1 Saat — Birlikte)*
- [ ] **1.1.** GitHub reposu aç, yukarıdaki klasör iskeletini ve `requirements.txt` dosyasını oluştur. *(20 dk)*
- [ ] **1.2.** Gerekli kütüphaneleri iki bilgisayarda da kur ve çalıştığını doğrula (`streamlit`, `plotly`, `transformers`, `torch`, `scikit-learn`, `pandas`, `emoji`, `wordcloud`, `youtube-comment-downloader` veya `google-api-python-client`). *(20 dk)*
- [ ] **1.3.** Aşağıdaki **Bölüm 4'teki Ortak Çıktı JSON Şemasını** kilitle ve `src/mock_data.py` içine 1 örnek yanıt koy — böylece iki kişi birbirini beklemeden çalışabilir. *(20 dk)*

---

### Blok 2: Veri Toplama & Arayüz İskeleti *(13:30 – 16:00 | 2.5 Saat — Paralel)*

#### Kişi A — Veri Toplama ve Ön İşleme
- [ ] **A2.1.** `src/fetcher.py`: YouTube URL'den `video_id` çıkar (normal link, `youtu.be`, Shorts destekli); video başlığı, kanal, kapak görseli ve en fazla 300–500 yorumu (metin, beğeni sayısı, tarih) çek. *(1 saat)*
- [ ] **A2.2.** Aynı video tekrar sorulursa anında dönmesi için `cache/{video_id}.json` önbellekleme mekanizmasını ekle. *(30 dk)*
- [ ] **A2.3.** `src/preprocess.py`: HTML/URL/fazla boşluk temizliği, zaman damgası (`mm:ss`) çıkarma, emojileri koruma/işleme ve kural tabanlı spam filtresi (link spam, tekrar eden promosyon kalıpları, çok kısa anlamsız metinler). *(1 saat)*

#### Kişi B — Dashboard İskeleti (Mock Veri ile)
- [ ] **B2.1.** `app.py`: Temiz Streamlit sayfa düzeni, üst başlık, kenar çubuğu (YouTube URL girişi, maksimum yorum sayısı seçimi, "Analiz Et" butonu, örnek hızlı demo videoları listesi). *(1 saat)*
- [ ] **B2.2.** Video Özet Kartı: Kapak görseli, başlık, kanal, toplam çekilen / temizlenen / spam yorum sayıları. *(45 dk)*
- [ ] **B2.3.** **Genel Video Değerlendirme Skoru (0–100)** için Plotly Gauge (ibre) grafiği ve otomatik durum rozeti (*Yüksek Memnuniyet / Olumlu / Tartışmalı / Düşük Memnuniyet*). *(45 dk)*

---

### Blok 3: Çekirdek NLP Motoru & Görselleştirmeler *(16:00 – 19:00 | 3 Saat — Paralel)*

#### Kişi A — NLP Modelleri ve Skorlama Motoru
- [ ] **A3.1.** `src/nlp_engine.py` — **Duygu Analizi:** `cardiffnlp/twitter-xlm-roberta-base-sentiment` (veya Türkçe ağırlıklıysa `savasy/bert-base-turkish-sentiment-cased`) modelini `batch_size=32` ile çalıştıran fonksiyonu yaz. *(1 saat)*
- [ ] **A3.2.** **Konu / Anahtar Kelime Çıkarımı:** Türkçe+İngilizce stop-word temizliği sonrası `TfidfVectorizer(ngram_range=(1, 2))` ile en öne çıkan 10–15 kavramı ve her kavramın geçtiği yorumların ortalama duygu skorunu hesapla *(bu sayede hafif bir Yön Bazlı Analiz / ABSA görünümü elde edilir!)*. *(45 dk)*
- [ ] **A3.3.** **Toksisite / Spam Oranı:** Basit Türkçe+İngilizce küfür/hakaret sözlüğü + spam oranı ile "Topluluk Sağlığı Skoru (0–100)" üret. *(30 dk)*
- [ ] **A3.4.** `src/scorer.py` — **Video Değerlendirme Motoru:** Beğeni ağırlıklı ($w_i = 1 + \ln(1 + \text{beğeni}_i)$) + Bayesian güven düzeltmeli ($m = 25$) 0–100 skorunu, karar etiketini ve en çok konuşulan zaman damgalarını hesaplayıp **Ortak JSON Şemasında** döndür. *(45 dk)*

#### Kişi B — İnteraktif Grafikler ve Öne Çıkan Kartlar
- [ ] **B3.1.** Duygu dağılımı pasta/bar grafiği (Pozitif / Nötr / Negatif) ve Topluluk Sağlığı göstergesi. *(45 dk)*
- [ ] **B3.2.** Öne Çıkan Konular / Anahtar Kelimeler bar grafiği (duyguya göre renklendirilmiş) + Kelime Bulutu (`wordcloud`). *(45 dk)*
- [ ] **B3.3.** Yorum kartları sekmesi: "En Pozitif 5 Yorum", "En Negatif 5 Yorum", "En Çok Beğenilen 5 Yorum" ve "Videonun En Çok Konuşulan Anları" (tıklanabilir YouTube zaman damgalı linkler: `youtube.com/watch?v=...&t=125s`). *(1 saat)*
- [ ] **B3.4.** Sonuçları CSV / JSON olarak indirme butonu. *(30 dk)*

---

### Blok 4: İlk Uçtan Uca Entegrasyon *(19:00 – 20:00 | 1 Saat — Birlikte)*
- [ ] **4.1.** `app.py` içindeki `mock_data` yerine Kişi A'nın gerçek `analyze_video(url)` fonksiyonunu bağla. *(30 dk)*
- [ ] **4.2.** 2 gerçek YouTube videosu üzerinde baştan sona çalıştır, veri uyuşmazlıklarını ve hız darboğazlarını tespit et. *(30 dk)*
> *Checkpoint:* Saat 20:00 itibarıyla **çalışan bir MVP ürününüz** elinizde olmalı!

---

### Blok 5: Bilimsel Değerlendirme, Kalibrasyon ve Cilalama *(20:00 – 22:30 | 2.5 Saat — Paralel)*

#### Kişi A — Model Karşılaştırması ve Kalibrasyon *(Akademik Puan İçin Çok Kritik!)*
- [ ] **A5.1.** Gerçek YouTube yorumlarından **100 yorumluk** mini test setini etiketle *(Kişi B ile 50–50 paylaşarak 20 dakikada bitirin!)*. *(30 dk)*
- [ ] **A5.2.** `eval/evaluate_models.py`: Bu 100 yorumda **Baseline (TF-IDF + Logistic Regression / mevcut hazır TR veri setinden eğitilmiş veya 5-fold CV)** vs. **Seçilen Transformer Modeli** kıyasla; Accuracy, Macro-F1 ve Confusion Matrix grafiğini PNG olarak kaydet. *(1 saat 15 dk)*
- [ ] **A5.3.** 5 farklı videoda (çok sevilen eğitim videosu, eleştirilen ürün incelemesi, tartışmalı gündem videosu, kısa video vb.) skorlama katsayılarını test edip doğrula. *(45 dk)*

#### Kişi B — Sağlamlaştırma ve Demo Hazırlığı
- [ ] **B5.1.** Uç durum kontrolleri: geçersiz URL, yorumları kapalı video, 0 yorumlu video, internet/API hatası için temiz uyarılar + işlem sırasında `st.progress` / `st.spinner`. *(45 dk)*
- [ ] **B5.2.** Modeli `@st.cache_resource` ile bellekte tut (her analizde tekrar yüklenmesin — 10 kat hız kazandırır!). *(15 dk)*
- [ ] **B5.3.** **4–5 farklı kategoride demo videosunu** analiz edip `cache/` klasörüne kaydet ve arayüzde "Hızlı Demo Videoları" butonları ekle *(sunumda internet/API sorunu olursa 0.1 saniyede kusursuz çalışır!)*. *(45 dk)*
- [ ] **B5.4.** *(Zaman kalırsa Bonus)* 2 videoyu yan yana skorlayıp karşılaştıran "Video Karşılaştır" sekmesini ekle. *(45 dk)*

---

### Blok 6: Rapor, README ve Sunum *(22:30 – 01:00 | 2.5 Saat — Paralel)*

#### Kişi A — Teknik Rapor İçeriği
- [ ] **A6.1.** Raporun teknik kısımlarını yaz: Problem Tanımı, Veri Toplama & Ön İşleme, Kullanılan NLP Modelleri, **Baseline vs. Transformer Karşılaştırma Tablosu + Confusion Matrix**, 0–100 Skorlama Formülü, Kısıtlar (ironi/argo) ve Gelecek Çalışmalar. *(2 saat)*
- [ ] **A6.2.** Kod temizliği ve kısa kod yorumları. *(30 dk)*

#### Kişi B — README, Ekran Görüntüleri ve Sunum Slaytları
- [ ] **B6.1.** Çalışan uygulamadan yüksek kaliteli ekran görüntüleri al ve kurulum adımlarıyla birlikte `README.md` dosyasını tamamla. *(45 dk)*
- [ ] **B6.2.** **8–10 slaytlık sunum** hazırla:
  1. Kapak & Problem Tanımı
  2. Sistem Mimarisi (veri akışı diyagramı)
  3. Veri Toplama & Ön İşleme (spam, emoji, zaman damgası)
  4. NLP Modelleri (Duygu Analizi + Konu/Anahtar Kelime + Toksisite)
  5. Deneysel Sonuçlar (Baseline vs. Transformer metrikleri & Confusion Matrix)
  6. Video Değerlendirme Skorlama Formülü
  7. Canlı Demo / Arayüz Ekran Görüntüleri
  8. Kısıtlar, Gelecek Çalışmalar ve Sonuç *(1 saat 15 dk)*
- [ ] **B6.3.** Kişi A'nın metinleriyle raporu tek PDF/DOCX halinde birleştir. *(30 dk)*

---

### Blok 7: Final Kontrol ve Sunum Provası *(Yarın Sabah | 08:30 – 10:00 | 1.5 Saat — Birlikte)*
- [ ] **7.1.** Kodu sıfırdan `streamlit run app.py` ile başlat, canlı 1 yeni video + 2 önbellekli demo videosuyla test et. *(30 dk)*
- [ ] **7.2.** 5–7 dakikalık sunum provası yap:
  - **Kişi A:** Mimari, NLP modelleri, skorlama formülü, deneysel sonuçlar.
  - **Kişi B:** Problem tanımı, canlı arayüz demosu, sonuçların yorumlanması. *(45 dk)*
- [ ] **7.3.** GitHub'a son `push`, rapor PDF ve sunum dosyasını yedekle (USB + Drive). *(15 dk)*

---

## 4. Ortak Veri Sözleşmesi (Kişi A ↔ Kişi B)

Blok 1'de bu şemaya uyarsanız entegrasyon 15 dakikada biter:

```json
{
  "video": {
    "id": "dQw4w9WgXcQ",
    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "title": "Örnek Video Başlığı",
    "channel": "Örnek Kanal",
    "thumbnail": "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg"
  },
  "stats": {
    "total_fetched": 300,
    "valid_comments": 274,
    "spam_filtered": 26,
    "toxic_count": 7
  },
  "evaluation": {
    "overall_score": 82.4,
    "sentiment_score": 84.1,
    "community_health_score": 91.0,
    "verdict": "Yüksek Memnuniyet",
    "distribution": {
      "positive": 68.2,
      "neutral": 19.7,
      "negative": 12.1
    }
  },
  "topics": [
    {"term": "anlatım çok iyi", "count": 28, "avg_sentiment": 0.89},
    {"term": "ses kalitesi", "count": 14, "avg_sentiment": -0.35}
  ],
  "timestamps": [
    {"time": "04:15", "seconds": 255, "mentions": 9, "avg_sentiment": 0.78}
  ],
  "highlights": {
    "top_positive": [{"text": "...", "likes": 120, "score": 0.96}],
    "top_negative": [{"text": "...", "likes": 15, "score": -0.91}],
    "top_liked": [{"text": "...", "likes": 540, "label": "positive"}]
  },
  "comments": [
    {"text": "...", "likes": 12, "label": "positive", "score": 0.88, "date": "2026-12-20"}
  ]
}
```

---

## 5. Hızlı Skorlama Formülü (`src/scorer.py`)

Her geçerli yorum $i$ için duygu skoru $s_i = P(\text{Pozitif}) - P(\text{Negatif}) \in [-1, +1]$ ve beğeni ağırlığı $w_i = 1 + \ln(1 + \text{beğeni}_i)$:

$$\bar{S} = \frac{\sum_{i=1}^{N} w_i \cdot s_i}{\sum_{i=1}^{N} w_i}, \qquad S_{\text{düz}} = \frac{N}{N + 25} \cdot \bar{S}$$

$$\text{Duygu Puanı} = 50 \cdot (S_{\text{düz}} + 1)$$

$$\text{Topluluk Sağlığı} = 100 \cdot \left(1 - \frac{\text{spam} + 2 \cdot \text{toksik}}{\text{toplam yorum}}\right)$$

$$\text{Genel Video Skoru} = \text{clip}\big(0.85 \cdot \text{Duygu Puanı} + 0.15 \cdot \text{Topluluk Sağlığı},\; 0,\; 100\big)$$

**Karar Etiketleri:**
- **80 – 100:** Yüksek Memnuniyet (Kesinlikle Önerilir)
- **65 – 79:** Genel Olarak Olumlu
- **45 – 64:** Dengeli / Tartışmalı İçerik *(negatif > %30 ise "Kutuplaşmış" olarak etiketle)*
- **0 – 44:** Düşük Memnuniyet

---

## 6. Risk Durumunda Acil Kesilecekler (Plan B)

Saat 20:00'de geride kalırsanız sırayla şunları çıkarın — çekirdek proje yine tam çalışır:
1. ~~2 Video Karşılaştırma sekmesi~~ (en son eklenir)
2. ~~Zaman damgası çıkarımı~~ (15 dk'da yapılamazsa atla)
3. ~~KeyBERT~~ → sadece `TfidfVectorizer` ile en sık geçen 10 anahtar kelime yeterli
4. **ASLA KESME:** YouTube yorum çekme + ön işleme + Transformer duygu analizi + 0–100 skorlama + Streamlit grafikleri + 100 yorumluk değerlendirme tablosu + önbellekli demo videoları.

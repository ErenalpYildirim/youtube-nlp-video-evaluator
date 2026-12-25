# YouTube NLP Video Evaluator

An NLP-based YouTube comment analysis and multi-dimensional video evaluation system built with PyTorch, Hugging Face Transformers, scikit-learn, and Streamlit.

The application collects top-level viewer comments from a YouTube URL, filters spam and toxicity, extracts key topics and video timestamps (`mm:ss`), predicts comment sentiment using our trained models, and aggregates the outputs into a 0–100 video scorecard.

---

## Trained Models (Hugging Face Hub & Local)

Large Transformer checkpoints are hosted publicly on Hugging Face Hub and are downloaded automatically when running the application. Lightweight models are stored directly in `models/`.

| Model | Languages | Location | Notes |
| :--- | :---: | :--- | :--- |
| **Fine-Tuned XLM-RoBERTa (Recommended)** | EN + TR | [erenalpyildirim/youtube-sentiment-xlmr-en-tr](https://huggingface.co/erenalpyildirim/youtube-sentiment-xlmr-en-tr) | Trained on TweetEval + Winvoker + GoEmotions (Stage 2B) |
| **Fine-Tuned DistilRoBERTa** | EN | [erenalpyildirim/youtube-sentiment-distilroberta-en](https://huggingface.co/erenalpyildirim/youtube-sentiment-distilroberta-en) | Lightweight English Transformer |
| **Custom BiLSTM + Attention** | EN | `models/bilstm_attention.pt` (13.0 MB) | 2-layer PyTorch BiLSTM trained from scratch |
| **Tuned TF-IDF + Logistic Regression** | EN | `models/classical_tfidf_logreg.joblib` (5.2 MB) | Word (1–2) + Char (3–5) TF-IDF, GridSearchCV tuned |
| **XLM-RoBERTa Pretrained** | EN + TR | [cardiffnlp/twitter-xlm-roberta-base-sentiment](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) | Pretrained baseline for comparison |

---

## Quick Start

Python 3.12 is recommended.

```bash
# 1. Clone the repository
git clone https://github.com/ErenalpYildirim/youtube-nlp-video-evaluator.git
cd youtube-nlp-video-evaluator

# 2. Create and activate a virtual environment (Windows)
py -3.12 -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit app
streamlit run app.py
```

Open `http://localhost:8501` in your browser. On the first run, the selected Transformer checkpoint is automatically downloaded from Hugging Face Hub and cached locally.

> **Optional YouTube API Key:** The app works without an API key using `youtube-comment-downloader` and YouTube oEmbed. If you prefer YouTube Data API v3, add `YOUTUBE_API_KEY=...` to a `.env` file in the project root.

---

## Video Evaluation Scoring

For each valid non-toxic comment $i \in \{1,\dots,N\}$ with predicted polarity $s_i = P(\text{positive}) - P(\text{negative}) \in [-1, +1]$ and like weight $w_i = 1 + \ln(1 + \text{likes}_i)$:

$$\bar{S} = \frac{\sum_{i=1}^{N} w_i s_i}{\sum_{i=1}^{N} w_i}, \qquad S_{\text{adj}} = \frac{N}{N + 25} \cdot \bar{S}, \qquad \text{Sentiment Score} = 50 \cdot (S_{\text{adj}} + 1)$$

$$\text{Community Health} = \text{clip}\!\left(100\left(1 - \frac{N_{\text{spam}} + 2N_{\text{toxic}}}{N_{\text{fetched}}}\right), 0, 100\right), \qquad K = 2 \cdot \min(P_{\text{pos}}, P_{\text{neg}})$$

$$\text{Overall Score} = \text{clip}\!\left(0.85 \cdot \text{Sentiment Score} + 0.15 \cdot \text{Community Health},\; 0,\; 100\right)$$

---

## Benchmark Summary

Models were trained on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) using fixed seed `42` and FP16 mixed precision.

### 1. Preprocessing Ablation (TweetEval Validation, N=2,000)

| Variant | Accuracy | Macro-F1 |
| :--- | :---: | :---: |
| Raw Text + Word Unigrams | 0.6530 | 0.6348 |
| Cleaned (No Emojis) + Word Unigrams | 0.6545 | 0.6357 |
| Cleaned + Emoji Tokens + Word (1–2 grams) | 0.6620 | 0.6418 |
| Cleaned + Emoji Tokens + Word (1–2) & Char (3–5) Union | **0.6840** | **0.6633** |

### 2. Cross-Architecture Comparison on Real TweetEval Test (N=12,284)

| Model | Val Macro-F1 | Test Acc | Test Macro-F1 |
| :--- | :---: | :---: | :---: |
| Complement Naive Bayes (`alpha=0.5`) | 0.6032 | 0.5662 | 0.5684 |
| Custom BiLSTM + Attention | 0.6442 | 0.5860 | 0.5834 |
| TF-IDF + LinearSVC (`C=0.25`) | 0.6581 | 0.6215 | 0.6032 |
| TF-IDF + Logistic Regression (`C=1.0`) | 0.6633 | 0.6152 | 0.6148 |
| Bilingual XLM-RoBERTa (Stage 1) | **0.7194** | 0.6844 | 0.6849 |
| **Fine-Tuned DistilRoBERTa** | 0.7121 | **0.6890** | **0.6905** |

### 3. Bilingual Fine-Tuning & Informal-Language Adaptation (XLM-RoBERTa)

| Stage | Training Corpus | GoEmotions Test F1 (N=4,575) | TweetEval Test F1 (N=12,284) | TR Winvoker Test F1 (N=5,000) | 3B1B Pred. Neg (/497, Unlabeled) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Stage 1 | TweetEval (25K) + Winvoker TR (25K) | 0.6264 | **0.6849** | 0.9014 | 17 (3.4%) |
| Stage 2A* | +18K Public 2025 YouTube + 6K TR | — | — | 0.9043 | — |
| **Stage 2B (Deployed)** | **+18K Human GoEmotions + EN/TR Replay** | **0.7397** | 0.6489 | **0.9131** | **12 (2.4%)** |

*\*Stage 2A achieved `0.6347 -> 0.7007` Macro-F1 on the held-out 3,000-comment AmaanP314 test split.*

### 4. CPU Deployment Optimization (Dynamic INT8 Quantization on Real TweetEval Test, N=500)

| Precision | Size (MB) | CPU Latency (ms/comment) | Speedup | Real Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| FP32 (DistilRoBERTa) | 313.3 | 10.75 | 1.00× | 0.6957 |
| **INT8 Dynamic** | **190.1 (-39.3%)** | **3.72** | **2.89×** | **0.7137** |

![Model Comparison](eval/model_comparison_chart.png)
![Data Quality Comparison](eval/goemotions_adaptation_comparison.png)

---

## Project Structure

```text
youtube-nlp-video-evaluator/
├── app.py                        # Streamlit + Plotly dashboard
├── src/
│   ├── fetcher.py                # YouTube comment/metadata collector and JSON cache
│   ├── preprocess.py             # Text cleaning, timestamp extraction, spam & toxicity filters
│   ├── nlp_engine.py             # Unified inference for Hugging Face, BiLSTM, and scikit-learn models
│   ├── scorer.py                 # 0–100 multi-dimensional video evaluation engine
│   └── mock_data.py              # Sample payload for UI preview
├── training/
│   ├── data_utils.py             # Dataset loaders and preprocessing variants
│   ├── train_classical.py        # Preprocessing ablation + GridSearchCV tuning
│   ├── train_bilstm.py           # Custom PyTorch BiLSTM + Attention training
│   ├── train_transformer.py      # LR sweep + DistilRoBERTa fine-tuning
│   ├── train_multilingual.py     # Bilingual EN + TR XLM-RoBERTa fine-tuning
│   ├── adapt_youtube_domain.py   # Stage 2A auto-labeled domain adaptation experiment
│   ├── adapt_goemotions.py       # Stage 2B human-annotated GoEmotions adaptation
│   ├── generate_real_benchmarks.py # Real TweetEval/GoEmotions plots, confusion matrices, and INT8 CPU benchmark
│   ├── optimize_model.py         # Legacy initial quantization helper (superseded by generate_real_benchmarks.py)
│   ├── upload_to_hf.py           # Script to publish fine-tuned checkpoints to Hugging Face Hub
│   └── run_all.py                # End-to-end training pipeline runner
├── models/                       # Local lightweight trained models (BiLSTM & TF-IDF+LogReg)
├── eval/                         # Saved metrics JSONs, benchmark plots, and evaluation CSVs
├── cache/                        # Cached demo video analyses
├── tests/test_core.py            # Unit tests (`python -m pytest -v tests/test_core.py`)
└── requirements.txt
```

## Reproducing Training & Tests

```bash
# Run unit tests
python -m pytest -v tests/test_core.py

# Reproduce English models + ablation + INT8 benchmark
python training/run_all.py

# Reproduce bilingual EN + TR XLM-RoBERTa (Stage 1 & Stage 2B)
python training/train_multilingual.py
python training/adapt_goemotions.py
```

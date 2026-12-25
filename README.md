# YouTube NLP Video Evaluator

**Natural Language Processing-Based YouTube Comment Analysis and Multi-Dimensional Video Evaluation System**

An end-to-end NLP research and application project that collects YouTube viewer comments, applies domain-specific preprocessing and spam/toxicity filtering, trains and benchmarks multiple sentiment architectures (**Classical ML, Custom PyTorch BiLSTM+Attention, and Fine-Tuned DistilRoBERTa**), optimizes deployment via **INT8 Dynamic Quantization**, and aggregates comment-level signals into a transparent **0–100 Video Evaluation Scorecard**.

---

## System Architecture

```text
YouTube URL ─► Metadata & Top-Level Comment Fetcher (API v3 / API-free Fallback + Cache)
                     │
                     ▼
          Preprocessing Pipeline (HTML/URL Clean, Emoji Tokens, Timestamp Extraction, Spam & Toxicity Filter)
                     │
      ┌──────────────┼──────────────┐
      ▼              ▼              ▼
Trained Sentiment  TF-IDF Keyphrase  Aspect-Based
Model Selector     Extraction        Quality Signals
(DistilRoBERTa /   (1-2 grams)       (5 Video Aspects)
 BiLSTM+Attn /
 Tuned LogReg)
      └──────────────┼──────────────┘
                     ▼
      Multi-Dimensional Video Scoring Engine (0–100)
      (Like-Weighting + Bayesian Smoothing + Polarization + Community Health)
                     │
                     ▼
        Interactive Streamlit + Plotly Dashboard
```

---

## Experimental Results & Benchmarks

All sentiment models were trained on the 3-class **`cardiffnlp/tweet_eval` (`sentiment`)** benchmark (**45,615 train / 2,000 validation / 12,284 test**) on an **NVIDIA RTX 4060 Laptop GPU** and evaluated both **in-domain** and on an unseen **YouTube Comment Domain-Transfer Test Set (`N=90`)**.

### 1. Preprocessing & Feature Engineering Ablation Study (Validation Set)
| Preprocessing & Feature Variant | Val Accuracy | Val Macro-F1 |
| :--- | :---: | :---: |
| 1. Raw Text + Word Unigrams | 0.6530 | 0.6348 |
| 2. Cleaned (No Emojis) + Word Unigrams | 0.6545 | 0.6357 |
| 3. Cleaned + Emoji Tokens + Word (1–2 grams) | 0.6620 | 0.6418 |
| **4. Cleaned + Emoji Tokens + Word (1–2) & Char (3–5) Union** | **0.6840** | **0.6633** |

### 2. Cross-Architecture Model Comparison
| Model Architecture | Optimization / Training Details | TweetEval Test Acc | TweetEval Test Macro-F1 | YouTube Test Acc | YouTube Test Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Complement Naive Bayes | GridSearchCV (`alpha`) | 0.5662 | 0.5684 | 0.7889 | 0.7889 |
| TF-IDF + LinearSVC (Calibrated) | GridSearchCV (`C`, `class_weight`) | 0.6215 | 0.6032 | 0.7222 | 0.7141 |
| TF-IDF + Logistic Regression | Word+Char Union + GridSearchCV | 0.6152 | 0.6148 | 0.7889 | 0.7897 |
| Custom BiLSTM + Attention | 2-layer BiLSTM from scratch, AdamW, class weights | 0.5860 | 0.5834 | 0.7556 | 0.7555 |
| **Fine-Tuned DistilRoBERTa (Ours)** | **LR sweep (`2e-5`), FP16, cosine warmup, weighted loss** | **0.6890** | **0.6905** | **0.9778** | **0.9778** |

### 3. Deployment Optimization: Dynamic INT8 Quantization (CPU)
| Precision | Model Size (MB) | CPU Latency (ms/comment) | Speedup | YouTube Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| FP32 (Original Fine-Tuned) | 313.3 MB | 4.43 ms | 1.00× | 0.9778 |
| **INT8 Dynamic Quantized** | **190.1 MB (-39.3%)** | **1.73 ms** | **2.57×** | **0.9662** |

### 4. Bilingual Transfer Learning: Fine-Tuned XLM-RoBERTa (English + Turkish)
Trained from pure `xlm-roberta-base` on **49,999 balanced EN + TR comments** (25,000 English `TweetEval` + 24,999 Turkish `Winvoker`, 3 epochs, FP16, cosine warmup, tempered class weights) with real-time ETA & loss telemetry (`training/train_multilingual.py`):

| Evaluation Benchmark | Samples | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: |
| EN TweetEval Test (In-Domain) | 12,284 | 0.6844 | 0.6849 |
| TR Winvoker Test (In-Domain) | 5,000 | **0.9340** | **0.8996** |
| EN YouTube Domain-Transfer Test | 90 | **0.9778** | **0.9779** |
| TR YouTube Domain-Transfer Test | 60 | **0.8167** | **0.8087** |

### 5. Iterative Error Analysis & Data-Quality Experiment (Stage 1 vs. 2A vs. 2B)
Live error analysis on 3Blue1Brown (`k7RM-ot2NWY`, 497 comments) revealed false negatives on informal slang/humor. We compared **auto-labeled web data (Stage 2A)** vs. **100% human-annotated Reddit slang data (Stage 2B — Google Research `GoEmotions`, ACL 2020)** (`training/adapt_goemotions.py`):

| Stage | Training Data Quality | GoEmotions Human Test F1 (N=4,575) | TR Winvoker Test F1 (N=5,000) | 3Blue1Brown False Negatives (/497) |
| :--- | :--- | :---: | :---: | :---: |
| Stage 1 (Baseline) | TweetEval + Winvoker (Human) | 0.6264 | 0.9014 | 17 (3.4%) |
| Stage 2A *(Negative Exp.)* | +18K `AmaanP314` YouTube (Auto-Labeled) | — *(Label Noise)* | 0.9043 | 27 (5.4% — Worse) ❌ |
| **Stage 2B (Deployed)** | **+18K `GoEmotions` (100% Human) + Replay** | **0.7397 (+11.33 pts)** | **0.9131 (+1.17 pts)** | **12 (2.4% — Best)** ✅ |

![GoEmotions Data Quality & Adaptation Comparison](eval/goemotions_adaptation_comparison.png)
![Model Comparison](eval/model_comparison_chart.png)
![Multilingual Learning Curves](eval/multilingual_learning_curves.png)
![Confusion Matrices](eval/confusion_matrices.png)

---

## Multi-Dimensional Video Scoring Formula

For each non-spam comment $i$ with continuous sentiment score $s_i = P(\text{pos}) - P(\text{neg}) \in [-1, +1]$ and like weight $w_i = 1 + \ln(1 + \text{likes}_i)$:

$$\bar{S} = \frac{\sum_{i=1}^{N} w_i \cdot s_i}{\sum_{i=1}^{N} w_i}, \qquad S_{\text{adj}} = \frac{N}{N + 25} \cdot \bar{S}, \qquad \text{Sentiment Score} = 50 \cdot (S_{\text{adj}} + 1)$$

$$\text{Community Health} = 100 \cdot \left(1 - \frac{\text{spam} + 2 \cdot \text{toxic}}{\text{total fetched}}\right), \qquad \text{Polarization} = 2 \cdot \min(P_{\text{pos}}, P_{\text{neg}})$$

$$\text{Overall Score} = \text{clip}\big(0.85 \cdot \text{Sentiment Score} + 0.15 \cdot \text{Community Health},\; 0,\; 100\big)$$

---

## Project Structure
```text
youtube-nlp-video-evaluator/
├── app.py                        # Interactive Streamlit + Plotly dashboard (5 tabs + live model switcher)
├── src/
│   ├── fetcher.py                # YouTube Data API v3 + API-free fallback + local JSON cache
│   ├── preprocess.py             # Cleaning, timestamp extraction, spam & toxicity filters
│   ├── nlp_engine.py             # Unified inference for Fine-Tuned DistilRoBERTa, BiLSTM, TF-IDF+LogReg
│   ├── scorer.py                 # 0-100 multi-dimensional video evaluation engine
│   └── mock_data.py              # Sample payload for instant UI preview
├── training/
│   ├── data_utils.py             # TweetEval + YouTube test loader, preprocessing variants, EDA plot
│   ├── train_classical.py        # Preprocessing ablation study + 3x GridSearchCV tuning
│   ├── train_bilstm.py           # Custom PyTorch BiLSTM + Additive Attention trained from scratch
│   ├── train_transformer.py      # LR sweep + full FP16 fine-tuning of distilroberta-base
│   ├── optimize_model.py         # Dynamic INT8 quantization benchmark + unified comparison charts
│   └── run_all.py                # End-to-end training & optimization orchestrator
├── eval/                         # Saved benchmark JSONs, confusion matrices, learning curves, YouTube test CSV
├── tests/test_core.py            # Automated pytest unit tests
├── cache/                        # Cached demo video analyses for reliable live presentations
└── requirements.txt
```

---

## Setup & Usage (Python 3.12 Recommended)

```powershell
# 1. Create and activate virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# (Optional) Install CUDA PyTorch for NVIDIA GPU training:
# pip install --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu128

# 3. Train and optimize all models (~10-12 min on RTX 4060)
python training/run_all.py

# 4. Run unit tests
python -m pytest -v tests/test_core.py

# 5. Launch interactive dashboard
streamlit run app.py
```

> **Pre-Trained Checkpoints (Zero-Setup):**
> - **Fine-Tuned XLM-RoBERTa (EN + TR, Stage 2B):** [huggingface.co/erenalpyildirim/youtube-sentiment-xlmr-en-tr](https://huggingface.co/erenalpyildirim/youtube-sentiment-xlmr-en-tr)
> - **Fine-Tuned DistilRoBERTa (EN):** [huggingface.co/erenalpyildirim/youtube-sentiment-distilroberta-en](https://huggingface.co/erenalpyildirim/youtube-sentiment-distilroberta-en)
> - **Custom BiLSTM+Attention (`13 MB`) & Tuned TF-IDF+LogReg (`5.2 MB`):** Included directly under `models/`.
>
> Large Transformer checkpoints are automatically downloaded from Hugging Face Hub on first launch when not present locally—simply clone the repo, install requirements, and run `streamlit run app.py`!

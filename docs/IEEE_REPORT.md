# An End-to-End Natural Language Processing Framework for Bilingual YouTube Comment Analysis and Multi-Dimensional Video Evaluation

**Authors:** Erenalp Yildirim, [Teammate Full Name]  
**Affiliation:** Department of Computer Engineering, [University Name], [City, Country]  
**Format:** IEEE Conference Paper Draft *(Compile-ready 2-column LaTeX source available at [`docs/ieee_report.tex`](ieee_report.tex))*

---

## Abstract
Evaluating online educational and informational videos on YouTube has become increasingly challenging following the removal of public dislike counts and the prevalence of spam, bot activity, and informal internet slang in comment sections. Naive sentiment aggregation—such as computing raw positive comment percentages—frequently misrepresents video quality due to sample-size bias, nested reply-thread skew, and high-engagement criticism. In this paper, we design, train, optimize, and deploy an end-to-end Natural Language Processing (NLP) framework for bilingual (English and Turkish) YouTube comment analysis and multi-dimensional video evaluation. We conduct a systematic preprocessing and feature engineering ablation study (+2.85 Macro-F1 gain), benchmark five distinct model families including tuned classical classifiers, a custom PyTorch BiLSTM with additive self-attention trained from scratch, and fine-tuned Transformer architectures (`distilroberta-base` and bilingual `xlm-roberta-base`) on an NVIDIA RTX 4060 GPU. For CPU deployment, dynamic INT8 quantization reduces Transformer model size by **39.3%** (313.3 MB to 190.1 MB) and delivers a **2.57×** inference speedup (1.73 ms/comment) with minimal accuracy loss. Crucially, live qualitative error analysis on real educational videos uncovers temporal slang shift, sentiment–target mismatch, and label-noise contamination from auto-labeled web datasets. A controlled data-quality experiment demonstrates that while auto-labeled YouTube data (Stage 2A) inflates false negatives on positive videos from **3.4% to 5.4%**, adapting on 100% human-annotated `GoEmotions` data with experience replay (Stage 2B) boosts informal-slang Macro-F1 by **+11.33 points** (`0.6264` to `0.7397`), improves Turkish Macro-F1 to **`0.9131`**, and cuts real-video false negatives down to **2.4%**. Finally, comment-level predictions are integrated into a transparent 0–100 Video Evaluation Scorecard combining like-weighting, Bayesian confidence smoothing, polarization detection, aspect-based satisfaction, and community health metrics inside an interactive multi-model Streamlit dashboard.

**Index Terms—** *Natural Language Processing, Sentiment Analysis, YouTube Comment Mining, Domain Adaptation, XLM-RoBERTa, BiLSTM-Attention, Model Quantization, Data Quality.*

---

## I. Introduction
YouTube hosts billions of hours of educational, technical, and entertainment video content, making viewer comments one of the richest remaining public signals of content quality—particularly after YouTube hid public dislike counts in 2021. However, manually inspecting hundreds of comments is infeasible for viewers, and simplistic positive-to-negative ratios fail to capture real-world nuances: a video with five positive comments should not outrank a video with five thousand positive comments; a single critique receiving thousands of likes carries far greater community consensus than an unliked remark; and a polarized video split evenly between praise and criticism is fundamentally different from a genuinely neutral tutorial.

Furthermore, deploying sentiment models directly onto YouTube comments introduces severe NLP challenges: (1) noisy informal syntax, emojis, timestamps, and promotional spam; (2) multilingual audiences mixing English and Turkish; (3) modern internet slang (e.g., *"goated"*, *"so damn underrated"*) and humorous hyperbole rarely represented in older training corpora; and (4) *sentiment–target mismatch*, where viewers express anger toward external entities (such as school instructors) in order to indirectly praise the video creator.

To address these gaps as a rigorous academic NLP study rather than a zero-shot wrapper, we make five key contributions:
1. **Resilient Data Ingestion & Domain-Specific Preprocessing:** Fault-tolerant YouTube collection (API v3 + API-free retry fallback + local JSON cache), nested-reply filtering, timestamp extraction, spam/toxicity screening, and model-tailored dual preprocessing pipelines.
2. **Controlled Ablation & Multi-Architecture Training:** Quantitative preprocessing ablation and training/hyperparameter optimization across classical ML (Complement NB, LinearSVC, Logistic Regression), deep learning from scratch (2-layer BiLSTM with masked additive attention), and fine-tuned Transformers (`distilroberta-base` and bilingual `xlm-roberta-base`).
3. **Empirical Data-Quality vs. Data-Volume Study:** Live error analysis leading to a controlled three-stage comparison proving that human-annotated informal data (`GoEmotions`, ACL 2020) outperforms noisy auto-labeled million-row web corpora on real YouTube videos.
4. **Deployment Optimization:** Post-training dynamic INT8 quantization yielding **2.57×** CPU speedup and **39.3%** size reduction.
5. **Multi-Dimensional Video Evaluation Engine:** A mathematically transparent 0–100 scoring framework integrating like-weighting, Bayesian smoothing, polarization detection, community health, aspect-based satisfaction, and an interactive multi-model Streamlit dashboard with live training ETA telemetry.

---

## II. Related Work
Classical sentiment pipelines pair sparse lexical features (TF-IDF over word and character $n$-grams) with linear models such as Logistic Regression, Linear SVM, or Complement Naive Bayes [8]. While computationally efficient on explicit sentiment cues, bag-of-words models struggle with long-range negation, idiomatic slang, and cross-lingual transfer.

Recurrent neural networks—particularly Bidirectional LSTMs with additive attention [7]—learn dense representations and weight informative tokens selectively, though training from scratch remains bounded by vocabulary coverage on informal user text.

Pre-trained Transformer architectures [1] such as RoBERTa [2], DistilRoBERTa [3], and multilingual XLM-RoBERTa [4] substantially outperform classical and recurrent baselines on informal social benchmarks such as TweetEval [5]. Recent literature emphasizes two practical challenges in real-world transfer: (i) fine-grained informal emotions and humor—captured by human-annotated corpora such as Google Research's GoEmotions [6]—frequently confound coarse polarity models, and (ii) weak or auto-labeled large-scale web datasets can introduce label-noise contamination and prior shift that degrade live qualitative performance despite boosting in-distribution scores.

---

## III. System Architecture and Engineering Decisions

![System Architecture](../eval/system_architecture.png)
*Fig. 1. End-to-end architecture of the bilingual YouTube comment analysis and multi-dimensional video evaluation framework.*

### A. Data Ingestion and Key Engineering Changes
Our ingestion module (`src/fetcher.py`) supports YouTube Data API v3 alongside an API-key-free fallback (`youtube-comment-downloader` + YouTube oEmbed) with local JSON caching. Live deployment exposed three critical engineering issues that we systematically diagnosed and resolved:
1. **Nested Reply-Thread Contamination:** Initial live testing on 3Blue1Brown's neural networks lecture (`aircAruvnKk`) yielded an anomalous **46.7% negative** rate (score `55.7/100`). Inspection revealed that nested reply threads (`reply=True`) from a single heated argument chain flooded the 60-comment sample. Restricting ingestion strictly to top-level viewer comments immediately corrected the distribution to **59.3% positive / 16.9% negative** (`65.8/100`).
2. **Transient Connection Drops (`RemoteDisconnected`):** Multi-page scraping occasionally triggered YouTube HTTP drops mid-stream. We added polite request pacing (`sleep=0.25s`), 3-attempt exponential backoff retries, and graceful partial-stream retention ($\ge 25$ comments).
3. **Runtime & Checkpoint Engineering:** Isolating a Python 3.12 virtual environment (instead of host Python 3.14) enabled full RTX 4060 CUDA acceleration (`torch 2.11.0+cu128`). Because fine-tuned Transformer weights exceed GitHub's 100 MB limit (313 MB and 1.06 GB), checkpoints are excluded via `.gitignore` and reproduced via `training/run_all.py` or distributed via a documented ZIP bundle.

### B. Domain-Specific Preprocessing Pipeline
We implement dual preprocessing strategies (`src/preprocess.py`, `training/data_utils.py`):
- **Transformer Track:** HTML unescaping, tag stripping, URL/mention normalization (`http`, `@user`), and elongation capping—preserving casing, punctuation, and emojis.
- **Classical/RNN Track:** Turkish-aware lowercasing, URL/timestamp removal, emoji-to-token conversion (`emoji.demojize`), and bilingual stop-word filtering.
- **Auxiliary Signals:** `H:MM:SS` / `MM:SS` timestamps are extracted before cleaning and clustered in 5-second buckets to surface the video's most discussed moments. Substring aspect checks initially produced false hits (e.g., Turkish `"ses"` matching English `"processes"`); switching to exact token-boundary lookup eliminated false aspect matches.

### C. Multi-Dimensional Video Evaluation Engine (0–100)
For each valid non-toxic comment $i \in \{1,\dots,N\}$ with model probabilities $(P_{\text{neg}}, P_{\text{neu}}, P_{\text{pos}})$, continuous polarity $s_i = P_{\text{pos},i} - P_{\text{neg},i} \in [-1, +1]$, and logarithmic like weight $w_i = 1 + \ln(1 + \text{likes}_i)$:

$$\bar{S} = \frac{\sum_{i=1}^{N} w_i s_i}{\sum_{i=1}^{N} w_i}, \qquad S_{\text{adj}} = \frac{N}{N + 25} \cdot \bar{S}, \qquad \text{Score}_{\text{sent}} = 50 \cdot (S_{\text{adj}} + 1)$$

$$\text{Score}_{\text{health}} = \text{clip}\!\left(100\left(1 - \frac{N_{\text{spam}} + 2N_{\text{toxic}}}{N_{\text{raw}}}\right), 0, 100\right), \qquad K = 2 \cdot \min(P_{\text{pos}}, P_{\text{neg}})$$

$$\text{Score}_{\text{overall}} = \text{clip}\!\left(0.85 \cdot \text{Score}_{\text{sent}} + 0.15 \cdot \text{Score}_{\text{health}}, 0, 100\right)$$

Verdicts map automatically to *Highly Recommended* ($\ge 80$), *Generally Positive* ($65$–$79$), *Polarized / Controversial* ($K \ge 0.56$ and $40 \le \text{Score}_{\text{overall}} \le 68$), *Mixed / Neutral* ($45$–$64$), and *Low Satisfaction* ($< 45$), complemented by TF-IDF keyphrase polarity extraction and 5 video-quality aspects (*Explanation & Clarity, Content & Accuracy, Audio & Visuals, Pacing & Editing, Usefulness & Value*).

---

## IV. Datasets and Experimental Setup
All training ran locally on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** and 16-core CPU using PyTorch 2.11+cu128, FP16 mixed precision (`torch.amp`), and seed `42`.

**Table I. Summary of Datasets Used Across Training and Evaluation**

| Dataset | Lang | Annotation | Train / Val / Test | Role |
| :--- | :---: | :---: | :---: | :--- |
| TweetEval Sentiment [5] | EN | Human | 45.6K / 2.0K / 12.3K | Stage 1 EN |
| Winvoker TR Sentiment | TR | Human | 25.0K / 2.0K / 5.0K | Stage 1 TR |
| AmaanP314 YouTube (2025) | EN | Auto (Noisy) | 18.0K / 2.0K / 3.0K | Stage 2A Neg. Exp. |
| GoEmotions [6] (ACL 2020) | EN | Human (3–5x) | 18.0K / 4.5K / 4.6K | Stage 2B Slang |
| YouTube Curated Test | EN / TR | Human | — / — / 90 EN, 60 TR | Domain Eval |
| 3Blue1Brown Live Audit | EN | Real Video | — / — / 497 comments | Live Error Audit |

![Dataset Distribution](../eval/dataset_distribution.png)
*Fig. 2. Class distributions of TweetEval (showing negative-class imbalance) and the balanced English YouTube domain-transfer test set ($N=90$).*

---

## V. Model Training, Optimization, and Quantitative Results

### A. Preprocessing & Feature Engineering Ablation Study
**Table II. Preprocessing & Feature Ablation on TweetEval Validation ($N=2{,}000$)**

| Preprocessing & Feature Variant | Val Accuracy | Val Macro-F1 |
| :--- | :---: | :---: |
| 1. Raw Text + Word Unigrams | 0.6530 | 0.6348 |
| 2. Cleaned (No Emojis) + Word Unigrams | 0.6545 | 0.6357 |
| 3. Cleaned + Emoji Tokens + Word (1–2 grams) | 0.6620 | 0.6418 |
| **4. Cleaned + Emoji + Word(1–2) & Char(3–5) Union** | **0.6840** | **0.6633 (+2.85)** |

![Ablation Study](../eval/ablation_study.png)
*Fig. 3. Incremental Macro-F1 gains from emoji tokenization and word+character $n$-gram feature fusion.*

### B. Hyperparameter Optimization & Five-Architecture Benchmark
- **Classical ML (3-Fold Stratified GridSearchCV):** Tuned Complement NB ($\alpha=0.5$), Calibrated LinearSVC ($C=0.25$, balanced), and Logistic Regression ($C=1.0$, balanced).
- **Custom BiLSTM + Additive Attention (From Scratch):** 2-layer BiLSTM (embed 128, hidden 128$\times$2, vocab 25K, dropout 0.35, LayerNorm, inverse-frequency class weights, AdamW `lr=2e-3`, early stopping at epoch 9; 51 s on RTX 4060).
- **Fine-Tuned DistilRoBERTa:** Learning-rate sweep over `{2e-5, 3e-5, 5e-5}` on a 10K subset selected **`lr=2e-5`** (`0.6568` Val F1 vs. `0.6564` and `0.6529`); full 3-epoch FP16 fine-tuning with tempered class weights and 10% cosine warmup completed in 7.8 min.

**Table III. Cross-Architecture Comparison (Trained on 45,615 TweetEval Samples; Curated YouTube Set Serves as a Clean Upper-Bound Check)**

| Model Architecture | TweetEval Test Acc ($N=12{,}284$) | TweetEval Test Macro-F1 *(Realistic)* | Curated YT Acc ($N=90$) | Curated YT Macro-F1 *(Upper-Bound)* |
| :--- | :---: | :---: | :---: | :---: |
| Complement NB ($\alpha=0.5$) | 0.5662 | 0.5684 | 0.7889 | 0.7889 |
| TF-IDF + LinearSVC ($C=0.25$) | 0.6215 | 0.6032 | 0.7222 | 0.7141 |
| TF-IDF + LogReg ($C=1.0$) | 0.6152 | 0.6148 | 0.7889 | 0.7897 |
| Custom BiLSTM + Attention (Scratch) | 0.5860 | 0.5834 | 0.7556 | 0.7555 |
| **Fine-Tuned DistilRoBERTa (Ours)** | **0.6890** | **0.6905** | **0.9778** | **0.9778** |

> **Methodological Note on Realistic vs. Curated Evaluation:** Because the 90-comment curated YouTube set consists of clean, explicitly phrased comments without heavy sarcasm or ambiguity, its `0.9778` Macro-F1 represents a **controlled upper-bound sanity indicator** rather than expected wild-web accuracy. True generalization performance on noisy, informal real-world text is reflected by the large-scale human-annotated benchmarks—**TweetEval Test ($N=12{,}284$, Macro-F1 `0.6905`)**, **GoEmotions Human Test ($N=4{,}575$, Macro-F1 `0.7397`)**, and **Winvoker Turkish Test ($N=5{,}000$, Macro-F1 `0.9131`)**—complemented by live auditing on 497 raw YouTube comments in Section VI.

![Model Comparison](../eval/model_comparison_chart.png)
*Fig. 4. In-domain TweetEval Test vs. YouTube Domain-Transfer Macro-F1 across five architectures.*

![BiLSTM Learning Curves](../eval/bilstm_learning_curves.png)
![Transformer Learning Curves](../eval/transformer_learning_curves.png)
*Fig. 5. Training/validation loss and Macro-F1 learning curves for BiLSTM+Attention (top) and Fine-Tuned DistilRoBERTa (bottom).*

![Confusion Matrices](../eval/confusion_matrices.png)
*Fig. 6. Side-by-side confusion matrices on the English YouTube domain test set ($N=90$).*

### C. Bilingual Fine-Tuning: XLM-RoBERTa (English + Turkish)
To support bilingual English + Turkish videos, we fine-tuned pure `xlm-roberta-base` on **49,999 balanced comments** (25,000 EN TweetEval + 24,999 TR Winvoker) for 3 epochs (FP16, 15.4 min) with live ETA/loss monitoring (`eval/live_training_status.json`).

**Table IV. Stage 1 Bilingual Fine-Tuned XLM-RoBERTa Results**

| Evaluation Benchmark | Samples | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: |
| EN TweetEval Test (In-Domain) | 12,284 | 0.6844 | 0.6849 |
| TR Winvoker Test (In-Domain) | 5,000 | 0.9340 | 0.8996 |
| EN YouTube Curated Test | 90 | 0.9778 | 0.9779 |
| TR YouTube Curated Test | 60 | 0.8167 | 0.8087 |

![Multilingual Learning Curves](../eval/multilingual_learning_curves.png)
*Fig. 7. Bilingual XLM-RoBERTa training loss and EN vs. TR validation Macro-F1.*

### D. Deployment Optimization: Dynamic INT8 Quantization (CPU)
**Table V. FP32 vs. Dynamic INT8 Quantization Benchmark on CPU**

| Precision | Size (MB) | Latency (ms/comment) | Speedup | YouTube Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| FP32 (Original) | 313.3 | 4.43 | 1.00× | 0.9778 |
| **INT8 Dynamic Quantized** | **190.1 (-39.3%)** | **1.73** | **2.57×** | **0.9662** |

---

## VI. Iterative Error Analysis, Challenges, and Data-Quality Study
Live deployment on 3Blue1Brown's *Linear Algebra* video (`k7RM-ot2NWY`, 497 top-level comments) uncovered false negatives caused by three concrete NLP failure modes:
1. **Temporal & Platform Slang Shift:** Modern YouTube praise such as *"This channel is so damn underrated"* (`-0.99`) and *"This playlist is so goated ... 😭"* (`-0.93`) was absent from 2013–2017 Twitter data.
2. **Sentiment–Target Mismatch:** Viewers expressing frustration toward school professors to praise the video creator (*"why dont the teachers just tell me this stuff lmao"*, `-0.87`).
3. **Humorous Hyperbole & Irony:** Playful exaggeration (*"im going to hunt down my math teachers for not explaining like this"*, `-0.79`; *"Bad Videos → This folder is empty"*, `-0.83`).

### A. Stage 2A (Negative Experiment): Auto-Labeled 1M YouTube Dataset
Fine-tuning on 18,000 comments from the 1.03M-row `AmaanP314/youtube-comment-sentiment` dataset (`VideoID`-grouped zero-leakage split) + 6,000 Turkish replay samples raised its own held-out test Macro-F1 by **+6.60 pts** (`0.6347 → 0.7007`) and fixed *"so damn underrated"* (`-0.99 → +0.91`). However, live auditing on the 497 real 3Blue1Brown comments exposed severe **label-noise contamination and negative prior shift**: false negatives rose from **17 (3.4%) to 27 (5.4%)**, flipping clear praise like *"Why are these videos SO good??!"* from **`+0.84` (Positive)** to **`-0.70` (Negative)** and *"you're spoiling us!"* from **`+0.87`** to **`-0.08`**.

### B. Stage 2B (Solution): Human-Annotated GoEmotions Adaptation
Reverting to clean Stage 1 and adapting on **18,000 100% human-annotated** Reddit comments from Google Research's `GoEmotions` [6] (official ACL 2020 3-class consensus mapping with natural priors) + 6,000 Turkish Winvoker + 4,000 TweetEval replay resolved the contamination:

**Table VI. Data-Quality Experiment: Stage 1 vs. Stage 2A (Auto-Labeled) vs. Stage 2B (Human)**

| Stage | Training Data Quality | GoEmotions Human F1 ($N=4{,}575$) | TR Test F1 ($N=5{,}000$) | 3Blue1Brown Negs (/497) |
| :--- | :--- | :---: | :---: | :---: |
| Stage 1 (Baseline) | TweetEval + Winvoker (Human) | 0.6264 | 0.9014 | 17 (3.4%) |
| Stage 2A *(Neg. Exp.)* | +18K Auto-Labeled YouTube | — *(Noisy)* | 0.9043 | 27 (5.4% — Worse) ❌ |
| **Stage 2B (Deployed)** | **+18K GoEmotions (100% Human) + Replay** | **0.7397 (+11.33)** | **0.9131 (+1.17)** | **12 (2.4% — Best)** ✅ |

![GoEmotions Data Quality Comparison](../eval/goemotions_adaptation_comparison.png)
*Fig. 8. Impact of human-labeled GoEmotions adaptation (+11.33 F1) and 55.6% false-negative reduction on 3Blue1Brown vs. noisy auto-labeled data.*

---

## VII. Conclusion and Future Work
This study demonstrates that combining fine-tuned multilingual Transformers with a multi-dimensional video scoring formulation (like-weighting, Bayesian smoothing, polarization, aspect satisfaction, and community health) produces actionable, transparent evaluations of YouTube content. Our iterative error analysis and three-stage adaptation study further prove that **annotation quality outweighs raw dataset scale**: human-annotated `GoEmotions` adaptation cut real-video false negatives by 55.6% compared to auto-labeled million-row web data while achieving 0.9131 Macro-F1 in Turkish and 0.7397 on informal English slang.

Future work will address residual *sentiment–target mismatch* via Target-Specific ABSA (separating sentiment toward the video creator from external subjects such as teachers), integrate an auxiliary sarcasm/irony detector (SemEval-2018), validate video-level rankings via human Spearman rank correlation, and host model checkpoints on Hugging Face Hub.

---

## References
1. A. Vaswani *et al.*, "Attention is all you need," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017.
2. Y. Liu *et al.*, "RoBERTa: A robustly optimized BERT pretraining approach," *arXiv:1907.11692*, 2019.
3. V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter," *arXiv:1910.01108*, 2019.
4. A. Conneau *et al.*, "Unsupervised cross-lingual representation learning at scale," in *Proc. ACL*, 2020, pp. 8440–8451.
5. F. Barbieri, J. Camacho-Collados, L. Espinosa-Anke, and L. Neves, "TweetEval: Unified benchmark and comparative evaluation for tweet classification," in *Findings EMNLP*, 2020, pp. 1644–1650.
6. D. Demszky *et al.*, "GoEmotions: A dataset of fine-grained emotions," in *Proc. ACL*, 2020, pp. 4040–4054.
7. D. Bahdanau, K. Cho, and Y. Bengio, "Neural machine translation by jointly learning to align and translate," in *Proc. ICLR*, 2015.
8. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
9. T. Wolf *et al.*, "Transformers: State-of-the-art natural language processing," in *Proc. EMNLP: System Demonstrations*, 2020, pp. 38–45.
10. A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, 2019.

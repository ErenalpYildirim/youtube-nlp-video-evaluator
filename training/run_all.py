"""Run the full NLP training, hyperparameter tuning, and INT8 optimization pipeline."""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.generate_real_benchmarks import main as run_real_benchmarks_and_int8
from training.train_bilstm import train_bilstm
from training.train_classical import train_and_tune_classical
from training.train_transformer import train_distilroberta


def main() -> None:
    t0 = time.time()
    print(">>> [1/4] Classical ML: Preprocessing Ablation + GridSearchCV Tuning")
    train_and_tune_classical()

    print("\n>>> [2/4] Deep Learning From Scratch: PyTorch BiLSTM + Attention")
    train_bilstm()

    print("\n>>> [3/4] Transfer Learning: Fine-Tuning DistilRoBERTa (LR Sweep + FP16)")
    train_distilroberta()

    print("\n>>> [4/4] Deployment Optimization: INT8 Quantization & Real Benchmark Plots")
    run_real_benchmarks_and_int8()

    print(f"\n=== Full Training & Optimization Pipeline Completed in {(time.time() - t0) / 60:.1f} min ===")


if __name__ == "__main__":
    main()

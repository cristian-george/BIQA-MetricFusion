"""
Ensemble Variant 6 — Features + Attention
==========================================
Extracts GAP features from each CNN → per-CNN projection + LayerNorm →
multi-head cross-attention with classical metrics as query →
MLP (Dense → LayerNorm → GELU → Dropout) → quality score.

Usage:
    cd variants/features_attention
    python main.py
"""
import os
import sys

_VARIANT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_VARIANT_DIR, '..', '..'))
sys.path.insert(0, _PROJECT_ROOT)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from util.tf_gpu import check_gpu_support, limit_gpu_memory, increase_cpu_num_threads

from model.ensemble_predictor_features_attention import (
    EnsemblePredictorFeaturesAttention,
)
from model.ensemble_trainer import EnsembleTrainer
from model.ensemble_evaluator import EnsembleEvaluator

if __name__ == "__main__":
    os.chdir(_VARIANT_DIR)

    use_gpu = check_gpu_support()
    if use_gpu:
        limit_gpu_memory(memory_limit=6.5 * 1024)
    else:
        increase_cpu_num_threads(num_threads=os.cpu_count())

    while True:
        print("\n=== Ensemble Variant: Features + Attention ===")
        print("1. Train")
        print("2. Evaluate")
        print("3. Model summary")
        print("0. Exit")

        try:
            option = int(input("Enter option: "))
        except ValueError:
            print("Invalid input.")
            continue

        if option == 0:
            break

        match option:
            case 1:
                predictor = EnsemblePredictorFeaturesAttention()
                EnsembleTrainer(predictor).train_model()
            case 2:
                predictor = EnsemblePredictorFeaturesAttention()
                EnsembleEvaluator(predictor).evaluate_model()
            case 3:
                predictor = EnsemblePredictorFeaturesAttention()
                predictor.summary()
            case _:
                print("Invalid option.")
                continue

        tf.keras.backend.clear_session()

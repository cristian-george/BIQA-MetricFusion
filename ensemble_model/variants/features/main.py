"""
Ensemble Variant 5 — Features
================================
Extracts deep features from GAP (Global Average Pooling) of each CNN instead of scalar scores.
Optionally reduces dimensionality (PCA, RandomForest, XGBoost).
Concatenates with classical metrics → Normalization → MLP → quality score.

Usage:
    cd variants/features
    python main.py
"""
import os
import sys

_VARIANT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_VARIANT_DIR, '..', '..'))
sys.path.insert(0, _PROJECT_ROOT)

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
# os.environ['XLA_FLAGS'] = '--xla_gpu_strict_conv_algorithm_picker=false'

import tensorflow as tf
from util.tf_gpu import check_gpu_support, limit_gpu_memory, increase_cpu_num_threads

from model.ensemble_predictor_features import EnsemblePredictorFeatures
from model.ensemble_trainer import EnsembleTrainer
from model.ensemble_evaluator import EnsembleEvaluator

if __name__ == "__main__":
    os.chdir(_VARIANT_DIR)

    use_gpu = check_gpu_support()
    if use_gpu:
        limit_gpu_memory(memory_limit=7.0 * 1024)
    else:
        increase_cpu_num_threads(num_threads=os.cpu_count())

    while True:
        print("\n=== Ensemble Variant: Features ===")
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
                predictor = EnsemblePredictorFeatures()
                EnsembleTrainer(predictor).train_model()
            case 2:
                predictor = EnsemblePredictorFeatures()
                EnsembleEvaluator(predictor).evaluate_model()
            case 3:
                predictor = EnsemblePredictorFeatures()
                predictor.summary()
            case _:
                print("Invalid option.")
                continue

        tf.keras.backend.clear_session()

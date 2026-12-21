import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm import tqdm

from model.ensemble_predictor_base import EnsemblePredictorBase
from model.vars import COL_MOS, COL_IMAGE_NAME, COL_PRED_MOS, IMAGE_EXTENSIONS, strip_norm_suffix
from config_parser.ensemble_evaluate_config_parser import EnsembleEvaluateConfigParser
from util.tf_dataset_pipeline import create_ensemble_dataset_pipeline
from util.np_metrics import compute_metrics as compute_eval_metrics, compute_mean_std
from util.metrics import compute_metrics as compute_classical_metrics, normalize_metrics


def get_file(test_directory, weights_path: str):
    """Generate output filename for saving predictions."""
    model_name = os.path.splitext(os.path.basename(weights_path))[0]
    dataset_name = os.path.basename(os.path.dirname(test_directory))
    test_dir_name = os.path.basename(test_directory)

    file_name = f'eval_ensemble_{model_name}_{dataset_name}_{test_dir_name}.csv'
    weights_directory = os.path.dirname(weights_path)
    file_path = os.path.join(weights_directory, file_name)
    return file_name, file_path


class EnsembleEvaluator:
    def __init__(self, predictor: EnsemblePredictorBase = None):
        self.predictor = predictor
        self.config_parser = EnsembleEvaluateConfigParser()
        self.evaluate_info = self.config_parser.parse()
        self.classical_algorithms = predictor.classical_algorithms if predictor else []

    def __compute_classical_metrics_for_df(self, test_df, test_directory):
        """Compute the classical metrics for the eval images, cached per dataset.

        Only metrics missing from the cache CSV are (re)computed and appended;
        existing columns are never overwritten. Failed/missing values are
        median-filled.
        """
        if not self.classical_algorithms:
            return test_df

        # Derive the base (un-normalized) metric names the model needs.
        base_names = list(dict.fromkeys(
            strip_norm_suffix(m) for m in self.classical_algorithms
        ))

        # Cache lives in the *parent* of test_directory, e.g.
        #   .../KonIQ-10K/test  →  .../KonIQ-10K/KonIQ-10K_test_classical_metrics.csv
        parent_dir = os.path.dirname(os.path.normpath(test_directory))
        dataset_name = os.path.basename(parent_dir)
        folder_name = os.path.basename(os.path.normpath(test_directory))
        cache_path = os.path.join(
            parent_dir, f'{dataset_name}_{folder_name}_classical_metrics.csv'
        )

        # ── Load existing cache (if any) ────────────────────────────────
        if os.path.isfile(cache_path):
            cache_df = pd.read_csv(cache_path)
            # Ensure image_name column exists for merging
            if COL_IMAGE_NAME not in cache_df.columns:
                cache_df = None
        else:
            cache_df = None

        # ── Determine which base metrics are missing from the cache ─────
        if cache_df is not None:
            cached_base = [c for c in base_names if c in cache_df.columns]
            missing_base = [c for c in base_names if c not in cache_df.columns]
        else:
            cached_base = []
            missing_base = list(base_names)

        # ── Compute only the missing metrics ────────────────────────────
        if missing_base:
            print(f"Computing {len(missing_base)} new classical metric(s) "
                  f"for {len(test_df)} images: {missing_base}")
            results = []
            for _, row in tqdm(test_df.iterrows(), total=len(test_df),
                               desc="Classical metrics"):
                image_path = os.path.join(test_directory, row[COL_IMAGE_NAME])
                try:
                    raw = compute_classical_metrics(
                        image_path, metrics=missing_base,
                    )
                    raw.update(normalize_metrics(raw))
                    results.append(raw)
                except Exception as e:
                    print(f"Error computing metrics for {image_path}: {e}")
                    # Fill with NaN for all expected columns (raw + _norm)
                    nan_keys = missing_base + [m + '_norm' for m in missing_base]
                    results.append({k: np.nan for k in nan_keys})

            new_metrics_df = pd.DataFrame(results)
            new_metrics_df[COL_IMAGE_NAME] = test_df[COL_IMAGE_NAME].values

            # ── Merge new columns into the cache ────────────────────────
            if cache_df is not None:
                # Merge on image_name; only add columns that don't exist yet.
                for col in new_metrics_df.columns:
                    if col != COL_IMAGE_NAME and col not in cache_df.columns:
                        mapping = new_metrics_df.set_index(COL_IMAGE_NAME)[col]
                        cache_df[col] = cache_df[COL_IMAGE_NAME].map(mapping)
            else:
                cache_df = new_metrics_df

            # ── Persist cache ───────────────────────────────────────────
            cache_df.to_csv(cache_path, index=False)
            print(f"Classical metrics cache saved to {cache_path}")
        else:
            print(f"All required classical metrics found in cache: {cache_path}")

        # ── Populate test_df from the (now complete) cache ──────────────
        cache_indexed = cache_df.set_index(COL_IMAGE_NAME)
        for col in self.classical_algorithms:
            if col in cache_indexed.columns:
                test_df[col] = test_df[COL_IMAGE_NAME].map(
                    cache_indexed[col]).values

        # ── Replace NaNs (failed computations / missing cache entries)
        #    with the per-column median, mirroring precompute_for_dataset ──
        for col in self.classical_algorithms:
            if col not in test_df.columns or not test_df[col].isna().any():
                continue
            n_nan = int(test_df[col].isna().sum())
            median = test_df[col].median()
            if pd.isna(median):
                print(f"  Warning: column '{col}' is entirely NaN — "
                      f"cannot fill with median, leaving as NaN.")
                continue
            test_df[col] = test_df[col].fillna(median)
            print(f"  Filled {n_nan} NaN(s) in '{col}' with median {median:.4f}")

        return test_df

    def __get_test_dataset(self, test_df, test_directory, cache_data=False,
                           uniform_image_size=True):
        has_scores = COL_MOS in test_df.columns
        has_classical = bool(self.classical_algorithms)
        has_pretrained = bool(self.predictor.pretrained_models) if self.predictor else True
        target = self.predictor.input_shape if self.predictor else (224, 224, 3)
        bsz = self.evaluate_info['batch_size']

        return create_ensemble_dataset_pipeline(
            test_df,
            test_directory,
            classical_algorithms=self.classical_algorithms if has_classical else None,
            is_training_data=False,
            batch_size=bsz,
            target_size=target,
            load_images=has_pretrained,
            cache_data=cache_data,
            uniform_image_size=uniform_image_size,
        )

    def __predict_scores(self, dataset):
        input_shape = self.predictor.input_shape
        scores = []
        has_classical = len(self.classical_algorithms) > 0
        has_pretrained = bool(self.predictor.pretrained_models)

        for batch in tqdm(dataset, total=len(dataset), desc='Predict scores'):
            # ── Classical-only mode (no images) ─────────────────────────────
            if not has_pretrained:
                if isinstance(batch, tuple) and len(batch) == 2:
                    # (metrics, scores) — labeled
                    metrics_batch, _ = batch
                else:
                    # metrics only — unlabeled
                    metrics_batch = batch

                batch_size = int(tf.shape(metrics_batch)[0])
                predictions = self.predictor.predict(metrics_batch, batch_size=batch_size)
                predictions = tf.squeeze(predictions, axis=1)
                scores.append(predictions.numpy())
                continue

            # ── Image-based modes ───────────────────────────────────────────
            # Handle all batch formats:
            #   labeled + classical:   ((image, metrics), score)
            #   labeled no-classical:  (image, score)
            #   unlabeled + classical: (image, metrics)
            #   unlabeled no-class.:   image  or  (image,)
            if has_classical:
                if isinstance(batch, tuple) and len(batch) == 3:
                    # Restructured as ((img, met), score) — already batched
                    inputs, _ = batch  # ((img, met), score)
                    images, metrics = inputs
                elif isinstance(batch, tuple) and len(batch) == 2:
                    # Could be ((img, met), score) or (img, met) w/o labels
                    first, second = batch
                    if isinstance(first, tuple):
                        images, metrics = first  # ((img, met), score)
                    else:
                        images, metrics = first, second  # (img, met)
                else:
                    raise ValueError(f"Unexpected batch format: {type(batch)}")
            else:
                if isinstance(batch, tuple):
                    images = batch[0]
                else:
                    images = batch
                metrics = None

            batch_size = int(tf.shape(images)[0])

            # Check if we have 5 patches (shape: batch, 5, H, W, C)
            images_shape = tf.shape(images)
            has_5patches = len(images.shape) == 5 and images.shape[1] == 5

            if has_5patches:
                # Reshape patches for prediction: (batch*5, H, W, C)
                patches = tf.reshape(images, (-1,) + tuple(input_shape))

                if metrics is not None:
                    # Repeat metrics for each patch: (batch, features) -> (batch*5, features)
                    metrics_repeated = tf.repeat(metrics, 5, axis=0)
                    patch_predictions = self.predictor.predict((patches, metrics_repeated), batch_size=batch_size * 5)
                else:
                    patch_predictions = self.predictor.predict(patches, batch_size=batch_size * 5)

                # Reshape back and average: (batch*5, 1) -> (batch, 5) -> (batch,)
                patch_predictions = tf.reshape(patch_predictions, (batch_size, 5))
                predictions = tf.reduce_mean(patch_predictions, axis=1)
            else:
                # Single image per sample
                if metrics is not None:
                    predictions = self.predictor.predict((images, metrics), batch_size=batch_size)
                else:
                    predictions = self.predictor.predict(images, batch_size=batch_size)
                predictions = tf.squeeze(predictions, axis=1)

            scores.append(predictions.numpy())

        return np.concatenate(scores, axis=0)

    def evaluate_model(self):
        weights_path = self.evaluate_info['weights_path']
        test_dirs = self.evaluate_info['test_dirs']
        test_lbs = self.evaluate_info['test_lbs']

        # Load the complete model for inference
        if weights_path.endswith('.keras') or weights_path.endswith('.h5'):
            if self.predictor is None:
                # Load the saved complete model
                self.predictor = EnsemblePredictorBase.load_for_inference(weights_path)
            else:
                self.predictor.load_weights(weights_path)
                self.predictor.compile()

        cache_flags = self.evaluate_info.get('cache_flags', [False] * len(test_dirs))
        uniform_flags = self.evaluate_info.get('uniform_flags', [True] * len(test_dirs))

        for idx, test_dir in enumerate(test_dirs):
            test_lb = test_lbs[idx] if test_lbs else None
            cache_data = cache_flags[idx] if idx < len(cache_flags) else False
            uniform_image_size = uniform_flags[idx] if idx < len(uniform_flags) else True
            file_name, file_path = get_file(test_dir, weights_path)
            print(f"--- Evaluating {test_dir} ---")

            if os.path.isfile(file_path):
                override = input(f"File {file_name} already exists. Override? (y/n): ").strip().lower()
                if override != 'y':
                    print("File not overridden. Loading existing results.")
                    df = pd.read_csv(file_path)
                    if 'true_MOS' not in df.columns:
                        print("'true_MOS' not found. Only stats will be printed.")
                        compute_mean_std(df['pred_MOS'])
                    else:
                        compute_eval_metrics(df['true_MOS'], df['pred_MOS'])
                    continue

            print(f"Evaluating and saving results to {file_name}...")
            self.__evaluate_and_save(test_dir, test_lb, file_path,
                                     cache_data=cache_data,
                                     uniform_image_size=uniform_image_size)

    def __evaluate_and_save(self, test_directory, test_lb, file_path,
                            cache_data=False, uniform_image_size=True):
        test_df = self.__load_test_dataframe(test_directory, test_lb)

        # Compute classical metrics on-the-fly if needed
        if self.classical_algorithms:
            test_df = self.__compute_classical_metrics_for_df(test_df, test_directory)

        dataset, _ = self.__get_test_dataset(
            test_df, test_directory, cache_data=cache_data,
            uniform_image_size=uniform_image_size)
        y_pred = self.__predict_scores(dataset)
        image_names = test_df[COL_IMAGE_NAME]

        if COL_MOS in test_df.columns:
            y_true = test_df[COL_MOS]
            compute_eval_metrics(y_true, y_pred)
            df = pd.DataFrame({COL_IMAGE_NAME: image_names, 'true_MOS': y_true, COL_PRED_MOS: y_pred})
        else:
            print("'MOS' not found. Only predicted stats will be printed.")
            compute_mean_std(y_pred)
            df = pd.DataFrame({COL_IMAGE_NAME: image_names, COL_PRED_MOS: y_pred})

        df.to_csv(file_path, index=False)
        print(f"Results saved to {file_path}")

    @staticmethod
    def __load_test_dataframe(test_directory, test_lb=None):
        if test_lb:
            return pd.read_csv(test_lb)

        image_names = sorted([
            f for f in os.listdir(test_directory)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        ])
        if not image_names:
            raise ValueError(f"No images found in {test_directory}")
        return pd.DataFrame({COL_IMAGE_NAME: image_names})

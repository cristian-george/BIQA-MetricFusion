import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from model.ensemble_predictor_base import EnsemblePredictorBase
from model.vars import preprocess_function
from util.tf_losses import get_loss_from_config
from util.tf_metrics import get_tf_metrics_from_config
from config_parser.ensemble_train_config_parser import EnsembleTrainConfigParser
from util.tf_dataset_pipeline import create_ensemble_dataset_pipeline
from model.callbacks.validation_callback import ValidationCallback
from model.callbacks.model_checkpoint_callbacks import get_model_checkpoint_callbacks
from model.callbacks.tensorboard_callback import get_tensorboard_callback
from model.callbacks.learning_rate_callback import LearningRateCallback
from model.callbacks.reduce_lr_callback import get_reduce_lr_on_plateau


class EnsembleTrainer:
    def __init__(self, predictor: EnsemblePredictorBase):
        self.predictor = predictor

        self.config_parser = EnsembleTrainConfigParser()
        self.train_info = self.config_parser.parse()

        self.__init_train_info()

    def __init_train_info(self):
        self.train_directory = self.train_info['train_directory']
        self.val_directory = self.train_info['val_directory']
        self.train_lb = self.train_info['train_lb']
        self.val_lb = self.train_info['val_lb']
        self.augment = self.train_info['augment']
        self.uniform_image_size = self.train_info['uniform_image_size']
        self.batch_size = self.train_info['batch_size']
        self.epoch_size = self.train_info['epoch_size']

        self.cache_val = self.train_info.get('cache_val', False)
        self.cache_normalization = self.train_info.get('cache_normalization', True)

        # Classical metrics CSV paths (optional)
        self.train_classical_csv = self.train_info.get('train_classical_csv', None)
        self.val_classical_csv = self.train_info.get('val_classical_csv', None)

        # Get classical algorithms from predictor config
        self.classical_algorithms = self.predictor.classical_algorithms

    def __save_train_config(self):
        callbacks_info = self.train_info['callbacks']
        model_checkpoint_info = callbacks_info.get('model_checkpoint', {})
        ckpt_dir = model_checkpoint_info.get('ckpt_dir', '')

        if ckpt_dir:
            os.makedirs(ckpt_dir, exist_ok=True)

            config = {
                "ensemble_model_config": self.predictor.config_parser.get_config_data(),
                "ensemble_train_config": self.config_parser.get_config_data(),
            }
            with open(os.path.join(ckpt_dir, 'config_ensemble.json'), 'w') as file:
                json.dump(config, file, indent=2)

    def __train_from_weights(self):
        continue_train = self.train_info['continue_train']

        self.weights = continue_train.get('from_weights', '')
        self.initial_epoch = continue_train.get('from_epoch', 0)

        if self.weights and self.initial_epoch >= 0:
            self.predictor.load_weights(self.weights)

    def __get_train_dataset(self):
        has_classical = bool(self.classical_algorithms)
        has_pretrained = bool(self.predictor.pretrained_models)

        # If using classical algorithms, load precomputed metrics file directly
        # (it already contains image_name, MOS, and metrics columns)
        if has_classical and self.train_classical_csv:
            train_df = pd.read_csv(self.train_classical_csv)
        else:
            train_df = pd.read_csv(self.train_lb)

        return create_ensemble_dataset_pipeline(
            train_df,
            self.train_directory,
            classical_algorithms=self.classical_algorithms if has_classical else None,
            is_training_data=True,
            batch_size=self.batch_size,
            target_size=self.predictor.input_shape,
            augment=self.augment,
            load_images=has_pretrained,
            uniform_image_size=self.uniform_image_size,
        )

    def __get_val_dataset(self):
        has_classical = bool(self.classical_algorithms)
        has_pretrained = bool(self.predictor.pretrained_models)

        # If using classical algorithms, load precomputed metrics file directly
        # (it already contains image_name, MOS, and metrics columns)
        if has_classical and self.val_classical_csv:
            val_df = pd.read_csv(self.val_classical_csv)
        else:
            val_df = pd.read_csv(self.val_lb)

        return create_ensemble_dataset_pipeline(
            val_df,
            self.val_directory,
            classical_algorithms=self.classical_algorithms if has_classical else None,
            is_training_data=False,
            batch_size=self.batch_size,
            target_size=self.predictor.input_shape,
            load_images=has_pretrained,
            cache_data=self.cache_val,
            uniform_image_size=self.uniform_image_size,
        )

    def __get_loss(self):
        return get_loss_from_config(self.train_info['loss'])

    def __get_metrics(self):
        return get_tf_metrics_from_config(self.train_info.get('metrics', ['plcc']))

    def __get_learning_rate(self):
        return self.train_info['lr'].get('value', 1e-4)

    def __get_callbacks(self):
        callbacks_info = self.train_info['callbacks']

        # Learning-rate logger callback
        callbacks = [LearningRateCallback()]

        # ReduceLROnPlateau callback (optional)
        reduce_lr_callback = get_reduce_lr_on_plateau(callbacks_info)
        if reduce_lr_callback is not None:
            callbacks.append(reduce_lr_callback)

        # TensorBoard callback
        tensorboard_callback = get_tensorboard_callback(callbacks_info)
        if tensorboard_callback:
            callbacks.append(tensorboard_callback)

        # ModelCheckpoint callbacks (+ optional per-checkpoint early stopping)
        model_checkpoint_callbacks = get_model_checkpoint_callbacks(callbacks_info)
        callbacks.extend(model_checkpoint_callbacks)

        return callbacks

    def __extract_features_for_normalization(self, train_dataset):
        """
        Extract the features to adapt the Normalization layer on.

        For input_normalizer variants (residual, features) this runs each CNN
        over the train set and returns CNN outputs (+ classical metrics); for
        classical_normalizer variants (features_attention) it returns the
        classical metrics only. Returns ``(features (N, dim), labels (N,))``.
        """
        # Determine whether we need CNN outputs or just classical metrics
        has_pretrained = len(self.predictor.pretrained_models) > 0
        needs_cnn = has_pretrained and (
            getattr(self.predictor, 'input_normalizer', None) is not None
        )

        print("Extracting features for input normalization"
              f" ({'CNN + classical' if needs_cnn else 'classical only'})...")

        # Build a graph-mode inference fn per CNN once. Graph mode keeps peak
        # GPU memory low (TF reuses/frees intermediate buffers), unlike an
        # eager ``model(x)`` call which can OOM under a tight GPU memory
        # limit — while still avoiding the per-batch setup overhead of
        # ``model.predict()``.
        infer_fns = {}
        if needs_cnn:
            for model_info in self.predictor.pretrained_models:
                infer_fns[model_info['name']] = tf.function(
                    lambda x, _m=model_info['model']: _m(x, training=False),
                    reduce_retracing=True,
                )

        all_features = []
        all_labels = []

        for batch in train_dataset:
            # Batch format depends on mode:
            #   NN + classical:   ((images, classical_metrics), labels)
            #   NN only:          (images, labels)
            #   Classical only:   (metrics, labels)
            inputs, labels = batch
            all_labels.append(labels.numpy())

            if isinstance(inputs, tuple):
                images, classical_metrics = inputs
            elif has_pretrained:
                images = inputs
                classical_metrics = None
            else:
                images = None
                classical_metrics = inputs

            if needs_cnn:
                # Run each CNN through its cached graph-mode inference fn.
                cnn_outputs = []
                for model_info in self.predictor.pretrained_models:
                    model_name = model_info['name']

                    preprocess_fn = preprocess_function.get(model_name)
                    inp = preprocess_fn(images) if preprocess_fn else images
                    output = infer_fns[model_name](inp).numpy()

                    cnn_outputs.append(output)

                # Concatenate CNN outputs
                if cnn_outputs:
                    cnn_features = np.concatenate(cnn_outputs, axis=-1)
                else:
                    cnn_features = None

                # Combine with classical metrics
                if cnn_features is not None and classical_metrics is not None:
                    batch_features = np.concatenate(
                        [cnn_features, classical_metrics.numpy()], axis=-1
                    )
                elif cnn_features is not None:
                    batch_features = cnn_features
                else:
                    batch_features = classical_metrics.numpy()
            else:
                # Classical metrics only (for attention variants)
                if classical_metrics is None:
                    raise ValueError(
                        "Predictor uses classical_normalizer, "
                        "but the dataset does not contain classical metrics."
                    )
                batch_features = classical_metrics.numpy()

            all_features.append(batch_features)

        all_features = np.concatenate(all_features, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        print(f"Extracted {len(all_features)} feature vectors "
              f"with shape {all_features.shape}")
        return all_features, all_labels

    @staticmethod
    def __file_signature(path):
        """(path, size, mtime) — used to invalidate caches on content change."""
        try:
            stat = os.stat(path)
            return [path, stat.st_size, int(stat.st_mtime)]
        except OSError:
            return [path, None, None]

    def __normalization_cache_key(self):
        """Key that invalidates the normalization cache when any input to
        the extraction pass changes: backbone weights, classical metrics,
        train data, or input shape.  (Feature reduction is applied *after*
        extraction, so it does not affect the raw cached features.)
        """
        key = {
            'input_shape': list(self.predictor.input_shape),
            'classical_algorithms': list(self.classical_algorithms),
            'train_lb': self.__file_signature(self.train_lb),
            'train_classical_csv': (
                self.__file_signature(self.train_classical_csv)
                if self.train_classical_csv else None
            ),
            'pretrained': [
                self.__file_signature(cfg.get('weights_path', ''))
                for cfg in self.predictor.pretrained_configs
            ],
        }
        return json.dumps(key, sort_keys=True)

    def __normalization_cache_path(self):
        callbacks_info = self.train_info['callbacks']
        ckpt_dir = callbacks_info.get('model_checkpoint', {}).get('ckpt_dir', '')
        base = ckpt_dir if ckpt_dir else '.'
        return os.path.join(base, 'normalization_features_cache.npz')

    def __get_normalization_features(self, train_dataset):
        """Return (features, labels) for the normalization pass, backed by a
        disk cache so the (slow) CNN feature extraction is done only once and
        reused across re-runs with identical inputs.
        """
        cache_path = self.__normalization_cache_path()
        key = self.__normalization_cache_key()

        if self.cache_normalization and os.path.isfile(cache_path):
            try:
                with np.load(cache_path, allow_pickle=True) as data:
                    if str(data['key']) == key:
                        features, labels = data['features'], data['labels']
                        print(f"Loaded normalization features from cache "
                              f"({cache_path}, shape {features.shape}) — "
                              f"skipping the CNN extraction pass.")
                        return features, labels
                print("Normalization cache is stale (inputs changed) — "
                      "recomputing.")
            except Exception as e:
                print(f"Could not read normalization cache ({e}) — recomputing.")

        features, labels = self.__extract_features_for_normalization(train_dataset)

        if self.cache_normalization:
            try:
                os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
                np.savez_compressed(
                    cache_path, features=features, labels=labels, key=key
                )
                print(f"Saved normalization features to cache ({cache_path}).")
            except Exception as e:
                print(f"Could not write normalization cache ({e}).")

        return features, labels

    def train_model(self):
        self.__save_train_config()
        self.__train_from_weights()

        has_pretrained = bool(self.predictor.pretrained_models)

        # Create datasets
        train_dataset, _ = self.__get_train_dataset()
        val_dataset, val_image_shape = self.__get_val_dataset()

        # Adapt the normalizer on training data (global mean/variance).
        # features variants use input_normalizer; features_attention uses
        # classical_normalizer (adapted on the classical metrics only).
        normalizer = getattr(self.predictor, 'input_normalizer', None) \
                     or getattr(self.predictor, 'classical_normalizer', None)
        if normalizer is not None:
            features_data, _ = self.__get_normalization_features(train_dataset)
            self.predictor.adapt_normalizer(features_data)
            del features_data  # Free memory

        # Compile model
        loss = self.__get_loss()
        metrics = self.__get_metrics()
        learning_rate = self.__get_learning_rate()

        self.predictor.compile(loss=loss, learning_rate=learning_rate, metrics=metrics)

        # Callbacks
        metric_names = self.train_info.get('metrics', ['plcc'])
        validation_callback = ValidationCallback(
            val_dataset,
            image_shape=val_image_shape,
            input_shape=self.predictor.input_shape,
            metric_names=metric_names,
            has_images=has_pretrained)

        # Train model
        self.predictor.fit(
            train_dataset,
            epochs=self.initial_epoch + self.epoch_size,
            initial_epoch=self.initial_epoch,
            callbacks=[validation_callback] + self.__get_callbacks()
        )

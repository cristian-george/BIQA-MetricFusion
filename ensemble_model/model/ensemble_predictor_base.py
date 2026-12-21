"""
Abstract base class for the ensemble predictor variants.

Holds the shared logic (config parsing, loading the frozen CNN sub-models,
compile/fit/predict/save wrappers, single-image prediction, summary).
Subclasses implement ``_build_ensemble_model()`` and ``adapt_normalizer()``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from keras import Model
from keras.layers import GlobalAveragePooling2D, GlobalMaxPooling2D, Flatten
from keras.optimizers import Adam

from config_parser.ensemble_model_config_parser import EnsembleModelConfigParser
from model.predictor import Predictor
from model.vars import strip_norm_suffix
from util.tf_metrics import plcc


class EnsemblePredictorBase(ABC):
    """Base class shared by every ensemble predictor variant."""

    # ── Construction ────────────────────────────────────────────────────────

    def __init__(self, config_path: str | None = None) -> None:
        self.config_parser = EnsembleModelConfigParser(
            **({"config_path": config_path} if config_path else {})
        )
        self.config: dict[str, Any] = self.config_parser.parse()

        self._init_fields()
        self._load_pretrained_models()
        self._build_ensemble_model()

    def _init_fields(self) -> None:
        """Initialize fields common to all variants.

        Subclasses may override (calling ``super()``) to add
        variant-specific fields.
        """
        self.pretrained_configs: list[dict] = self.config['pretrained_models']
        self.classical_algorithms: list[str] = self.config['classical_algorithms']
        self.input_shape: tuple[int, ...] = self.config['input_shape']
        self.mlp_dense: list[int] = self.config['mlp_dense']
        self.mlp_dropout: list[float] = self.config['mlp_dropout']
        self.mlp_output_units: int = self.config['mlp_output_units']

        self.pretrained_models: list[dict] = []
        self.model: Model | None = None

    def _load_pretrained_models(self) -> None:
        """Load all pretrained CNN sub-models from configuration."""
        for i, model_cfg in enumerate(self.pretrained_configs):
            predictor = Predictor(
                input_shape=self.input_shape,
                config_path=model_cfg['config_path'],
                model_name=f"predictor_{i}_{model_cfg['name']}")
            predictor.load_weights(model_cfg['weights_path'])

            self.pretrained_models.append({
                'name': model_cfg['name'],
                'model': predictor.model,
                'predictor': predictor,
            })

    # ── Abstract – each variant implements this ─────────────────────────────

    @abstractmethod
    def _build_ensemble_model(self) -> None:
        """Build the Keras functional model and assign it to "self.model"."""

    @abstractmethod
    def adapt_normalizer(self, features_data: np.ndarray) -> None:
        """Adapt the normalization layer(s) on training data."""

    # ── Feature submodel extraction (used by features variants) ────────────

    @staticmethod
    def _extract_feature_model(full_model: Model) -> Model:
        """Return a submodel that stops at the last pooling/flatten layer.

        The returned model shares weight objects with *full_model*.
        """
        target_types = (GlobalAveragePooling2D, GlobalMaxPooling2D, Flatten)

        feature_layer = None
        for layer in full_model.layers:
            if isinstance(layer, target_types):
                feature_layer = layer

        if feature_layer is None:
            raise ValueError(
                f"No pooling/flatten layer found in '{full_model.name}'. "
                "Cannot extract features."
            )

        feature_model = Model(
            inputs=full_model.input,
            outputs=feature_layer.output,
            name=f"{full_model.name}_features"
        )
        feature_model.trainable = False
        for layer in feature_model.layers:
            layer.trainable = False

        return feature_model

    # ── Keras model wrappers ────────────────────────────────────────────────

    def compile(self, loss=None, learning_rate: float = 0.001, metrics=None) -> None:
        if metrics is None:
            metrics = [plcc]
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=loss,
            metrics=metrics,
        )

    def fit(self, data, epochs: int, initial_epoch: int,
            callbacks: list, validation_data=None):
        return self.model.fit(
            data,
            validation_data=validation_data,
            epochs=epochs,
            initial_epoch=initial_epoch,
            callbacks=callbacks,
        )

    def predict(self, data, batch_size: int):
        return self.model.predict(data, batch_size=batch_size, verbose=0)

    def load_weights(self, weights_path: str) -> None:
        self.model.load_weights(weights_path)

    def save_weights_only(self, weights_path: str) -> None:
        self.model.save_weights(weights_path)
        print(f"Weights saved to: {weights_path}")

    def save_complete_model(self, save_path: str) -> None:
        self.model.save(save_path)
        print(f"Complete model saved to: {save_path}")

    @classmethod
    def load_for_inference(cls, model_path: str, custom_objects: dict | None = None):
        import tensorflow as tf
        objs = {'plcc': plcc}
        if custom_objects:
            objs.update(custom_objects)
        return tf.keras.models.load_model(model_path, custom_objects=objs)

    # ── Summary ─────────────────────────────────────────────────────────────

    def summary(self) -> None:
        self.model.summary(show_trainable=True)
        print(f"\nNo. of layers: {len(self.model.layers)}")
        print(f"No. of pretrained models: {len(self.pretrained_models)}")
        print(f"No. of classical algorithms: {len(self.classical_algorithms)}")
        self._print_architecture_info()

    def _print_architecture_info(self) -> None:
        """Override in a subclass to print variant-specific details."""

    # ── Single-image prediction ─────────────────────────────────────────────

    def _load_image_and_metrics(self, image_path: str):
        """Load and preprocess a single image and its classical metrics.

        Returns:
            (img, metrics): img is a (1, H, W, C) float32 array.
                            metrics is a (1, num_classical) array, or None
                            when no classical metrics are configured.
        """
        import cv2

        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.input_shape[1], self.input_shape[0]))
        img = img.astype(np.float32)
        img = np.expand_dims(img, axis=0)

        if not self.classical_algorithms:
            return img, None

        from util.metrics import compute_metrics, normalize_metrics

        base_names = list(dict.fromkeys(
            strip_norm_suffix(m) for m in self.classical_algorithms
        ))
        raw = compute_metrics(image_path, metrics=base_names)
        raw.update(normalize_metrics(raw))
        metrics_array = np.array(
            [[raw[k] for k in self.classical_algorithms]], dtype=np.float32
        )
        return img, metrics_array

    def predict_single_image(self, image_path: str) -> float:
        """Predict quality score for a single image.

        Classical metrics are computed on-the-fly when needed.
        """
        img, metrics = self._load_image_and_metrics(image_path)
        if metrics is not None:
            prediction = self.model.predict((img, metrics), verbose=0)
        else:
            prediction = self.model.predict(img, verbose=0)
        return float(prediction[0, 0])

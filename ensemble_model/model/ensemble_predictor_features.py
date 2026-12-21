"""
Ensemble Predictor – Feature-Extraction Architecture.

Extracts the GAP feature vector from each frozen CNN (instead of its scalar
score), concatenates them with the optional classical metrics, normalizes,
and feeds an MLP that predicts the quality score.
"""

from keras import Model
from keras.layers import (
    Dense, Dropout, Concatenate, Input, LayerNormalization,
    Activation, Lambda, Normalization,
)

from model.ensemble_predictor_base import EnsemblePredictorBase
from model.vars import preprocess_function


class EnsemblePredictorFeatures(EnsemblePredictorBase):
    """Ensemble over per-CNN GAP features (+ optional classical metrics) -> MLP."""

    def _init_fields(self):
        super()._init_fields()
        self.input_normalizer = None

    def _load_pretrained_models(self):
        """Load each pretrained CNN and keep its feature sub-model (GAP output)."""
        from model.predictor import Predictor
        for i, model_cfg in enumerate(self.pretrained_configs):
            predictor = Predictor(
                input_shape=self.input_shape,
                config_path=model_cfg['config_path'],
                model_name=f"predictor_{i}_{model_cfg['name']}")
            predictor.load_weights(model_cfg['weights_path'])

            feature_model = self._extract_feature_model(predictor.model)
            self.pretrained_models.append({
                'name': model_cfg['name'],
                'model': feature_model,
                'predictor': predictor,
            })
            print(f"  [{model_cfg['name']}] feature dim = "
                  f"{feature_model.output_shape[-1]}")

    def _build_ensemble_model(self):
        """Concatenate CNN features (+ metrics) -> Normalization -> MLP -> score."""
        has_pretrained = len(self.pretrained_models) > 0
        num_classical = len(self.classical_algorithms)
        has_classical = num_classical > 0

        if has_pretrained:
            image_input = Input(shape=self.input_shape, name='image_input')
        if has_classical:
            classical_input = Input(
                shape=(num_classical,), name='classical_metrics_input')

        # Extract features from each CNN (with model-specific preprocessing).
        feature_outputs = []
        for model_info in self.pretrained_models:
            feature_model = model_info['model']
            model_name = model_info['name']
            preprocess_fn = preprocess_function.get(model_name)
            if preprocess_fn:
                preprocessed = Lambda(
                    lambda x, fn=preprocess_fn: fn(x),
                    name=f'preprocess_{model_name}'
                )(image_input)
                features = feature_model(preprocessed)
            else:
                features = feature_model(image_input)
            feature_outputs.append(features)

        # Concatenate features + optional classical metrics.
        if feature_outputs and has_classical:
            combined = Concatenate(name='feature_concatenation')(
                feature_outputs + [classical_input])
            inputs = [image_input, classical_input]
        elif feature_outputs:
            combined = (Concatenate(name='feature_concatenation')(feature_outputs)
                        if len(feature_outputs) > 1 else feature_outputs[0])
            inputs = [image_input]
        else:
            combined = classical_input
            inputs = [classical_input]

        # Normalize (adapted on training data), then MLP.
        self.input_normalizer = Normalization(axis=-1, name='input_normalization')
        x = self.input_normalizer(combined)

        for i, (units, dropout_rate) in enumerate(
                zip(self.mlp_dense, self.mlp_dropout)):
            x = Dense(units, kernel_initializer='he_normal',
                      name=f'mlp_dense_{i}')(x)
            x = LayerNormalization(name=f'mlp_ln_{i}')(x)
            x = Activation('gelu', name=f'mlp_gelu_{i}')(x)
            x = Dropout(dropout_rate, name=f'mlp_dropout_{i}')(x)

        output = Dense(self.mlp_output_units, kernel_initializer='he_normal',
                       name='quality_score_output')(x)

        self.model = Model(inputs=inputs, outputs=output,
                           name='ensemble_feature_predictor')

    def adapt_normalizer(self, features_data):
        """Adapt the input Normalization on training features (before compile)."""
        if self.input_normalizer is not None:
            self.input_normalizer.adapt(features_data)
            print(f"Normalizer adapted on {len(features_data)} samples")
            print(f"  Mean: {self.input_normalizer.mean.numpy()}")
            print(f"  Variance: {self.input_normalizer.variance.numpy()}")

    def _print_architecture_info(self):
        dims = [m['model'].output_shape[-1] for m in self.pretrained_models]
        print(f"Feature dimensions per CNN: {dims}")
        print("Architecture: FEATURE EXTRACTION (GAP features + metrics -> MLP -> score)")

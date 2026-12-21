"""
Ensemble Predictor – Residual Architecture.

The mean of the CNN scores is the baseline; a zero-initialized MLP learns a
correction from the scores (+ optional classical metrics):

    output = mean(CNN scores) + MLP_correction(scores, metrics)

The correction MLP receives the raw concatenated features — there is no adapted
``Normalization`` layer, so the trainer runs no full-dataset adapt pass before
the first epoch (its per-layer LayerNorm still conditions the MLP).
"""

from keras import Model
from keras.layers import (
    Add,
    Activation,
    Average,
    Concatenate,
    Dense,
    Dropout,
    Input,
    Lambda,
    LayerNormalization,
)

from model.ensemble_predictor_base import EnsemblePredictorBase
from model.vars import preprocess_function


class EnsemblePredictorResidual(EnsemblePredictorBase):
    """
    Residual ensemble: CNN-score mean + a zero-initialized MLP correction.

    Architecture (raw features to the correction MLP, no input normalization):
        CNN₁ ──→ score₁ ──┐
        CNN₂ ──→ score₂ ──┤──→ Average ──────────────────────────── (+) ──→ output
                          │                                          ↑
                          ├── Concat(scores, metrics) → MLP → correction
        classical metrics ─┘   (raw features, no Normalization/adapt)
    """

    def _init_fields(self):
        super()._init_fields()
        # No ``input_normalizer`` is ever built.  Keeping the attribute as
        # None makes the trainer's normalization/adapt pass a no-op
        # (see EnsembleTrainer.train_model), so nothing touches the whole
        # dataset before the first epoch.
        self.input_normalizer = None

    # ── Graph construction ────────────────────────────────────────────────────

    def _build_ensemble_model(self):
        """Build the residual model WITHOUT input normalization."""
        image_input = Input(shape=self.input_shape, name='image_input')

        num_classical = len(self.classical_algorithms)
        has_classical = num_classical > 0
        if has_classical:
            classical_input = Input(shape=(num_classical,), name='classical_metrics_input')

        # ── 1. Get CNN scores ────────────────────────────────────────────────
        neural_outputs = []   # each is a tensor (batch, 1)
        for i, model_info in enumerate(self.pretrained_models):
            model = model_info['model']
            model_name = model_info['name']

            preprocess_fn = preprocess_function.get(model_name)
            if preprocess_fn:
                preprocessed = Lambda(
                    lambda x, fn=preprocess_fn: fn(x),
                    name=f'preprocess_{model_name}'
                )(image_input)
                output = model(preprocessed)
            else:
                output = model(image_input)

            neural_outputs.append(output)

        # ── 2. Baseline = CNN scores mean ────────────────────────────────────
        if len(neural_outputs) > 1:
            cnn_baseline = Average(name='cnn_baseline_average')(neural_outputs)
        else:
            cnn_baseline = neural_outputs[0]

        # ── 3. Build feature vector for correction MLP (NO normalization) ────
        # Concatenate individual CNN scores + classical metrics
        correction_features = []
        correction_features.extend(neural_outputs)
        if has_classical:
            correction_features.append(classical_input)

        if len(correction_features) > 1:
            combined = Concatenate(name='correction_feature_concat')(correction_features)
        else:
            combined = correction_features[0]

        # Raw features feed the correction MLP directly — no adapted
        # Normalization layer (and therefore no pre-epoch adapt pass).
        x = combined

        # ── 4. Correction MLP ────────────────────────────────────────────────
        for i, (units, dropout_rate) in enumerate(zip(self.mlp_dense, self.mlp_dropout)):
            x = Dense(units, kernel_initializer='he_normal', name=f'correction_dense_{i}')(x)
            x = LayerNormalization(name=f'correction_ln_{i}')(x)
            x = Activation('gelu', name=f'correction_gelu_{i}')(x)
            x = Dropout(dropout_rate, name=f'correction_dropout_{i}')(x)

        # Output: a single scalar = the correction
        # Zero initialization: initially the correction is ~0, output ≈ CNN mean
        correction = Dense(
            1,
            kernel_initializer='zeros',
            bias_initializer='zeros',
            name='correction_output'
        )(x)

        # ── 5. Final output = baseline + correction ─────────────────────────
        output = Add(name='residual_output')([cnn_baseline, correction])

        # Build model
        if has_classical:
            inputs = [image_input, classical_input]
        else:
            inputs = [image_input]

        self.model = Model(
            inputs=inputs,
            outputs=output,
            name='ensemble_residual_predictor'
        )

    # ── Public methods ────────────────────────────────────────────────────────

    def adapt_normalizer(self, features_data):
        """No-op: this variant has no adapted Normalization layer.

        Implemented only to satisfy the abstract base class.  The trainer
        never calls it because ``input_normalizer`` is None (the whole
        normalization/adapt pass is skipped).
        """
        return

    def _print_architecture_info(self):
        print("Architecture: RESIDUAL (output = CNN_mean + MLP_correction; "
              "raw features to MLP, no adapt pass)")

"""
Ensemble Predictor – Feature-Level Cross-Attention.

Each frozen CNN's GAP features are projected to a common ``d_model`` (+ LayerNorm)
and stacked; the classical metrics form the Query in a multi-head cross-attention
over those features (Keys/Values). An MLP maps the attended features (+ normalized
metrics) to the quality score. Attention weights are exposed for interpretability.

Matches ``best_model_10.weights.h5``; Keras 3 ``.weights.h5`` loading is
positional, so the descriptive layer names load the saved weights correctly as
long as layer-creation order and shapes match.
"""

import tensorflow as tf
from keras import Model
from keras.layers import (
    Activation,
    Concatenate,
    Dense,
    Dropout,
    Input,
    Lambda,
    Layer,
    LayerNormalization,
    Normalization,
)

from model.ensemble_predictor_base import EnsemblePredictorBase
from model.vars import preprocess_function


# ═══════════════════════════════════════════════════════════════════════════════
# Custom Layer: Feature-Level Multi-Head Cross-Attention
# ═══════════════════════════════════════════════════════════════════════════════

class FeatureCrossAttention(Layer):
    """Multi-head cross-attention: classical metrics (query) over the projected
    CNN features (keys/values).

    Call inputs ``[cnn_projected (batch, num_cnns, d_model), classical_feats
    (batch, num_classical)]``; returns ``(attended (batch, d_model),
    weights (batch, num_heads, num_cnns))``.
    """

    def __init__(self, d_model=128, num_heads=4, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        assert d_model % num_heads == 0, (
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        )
        self.d_head = d_model // num_heads
        self.attn_dropout = dropout

    def build(self, input_shape):
        # Per-CNN feature projections → d_model (separate key and value)
        # We can't know the number of CNNs at build time if the input
        # is a list, so we use shared Dense projections.
        # Alternatively, we project individually — but shared Dense is
        # simpler and works well even if dimensions differ.

        # Query from classical metrics
        self.W_q = Dense(self.d_model, use_bias=False, name='attn_query_proj')

        # Key and Value — shared projections (applied on features already
        # projected to d_model by the per-CNN projection layer)
        self.W_k = Dense(self.d_model, use_bias=False, name='attn_key_proj')
        self.W_v = Dense(self.d_model, use_bias=False, name='attn_value_proj')

        # Output projection (after concatenating heads)
        self.W_o = Dense(self.d_model, use_bias=False, name='attn_output_proj')

        # LayerNorm + Dropout
        self.layer_norm = LayerNormalization(name='attn_layer_norm')
        self.dropout_layer = Dropout(self.attn_dropout)

        self.scale = tf.math.sqrt(tf.cast(self.d_head, tf.float32))

    def call(self, inputs, training=None):
        cnn_projected, classical_feats = inputs
        # cnn_projected: (batch, num_cnns, d_model) — already uniformly projected
        # classical_feats: (batch, num_classical)

        batch_size = tf.shape(cnn_projected)[0]
        num_cnns = tf.shape(cnn_projected)[1]

        # ── Query: (batch, 1, d_model) ──────────────────────────────────────
        Q = self.W_q(classical_feats)  # (batch, d_model)
        Q = tf.expand_dims(Q, axis=1)  # (batch, 1, d_model)

        # ── Keys & Values: (batch, num_cnns, d_model) ───────────────────────
        K = self.W_k(cnn_projected)  # (batch, num_cnns, d_model)
        V = self.W_v(cnn_projected)  # (batch, num_cnns, d_model)

        # ── Reshape for multi-head ────────────────────────────────────────
        # (batch, seq, d_model) → (batch, num_heads, seq, d_head)
        Q = self._split_heads(Q, batch_size)  # (batch, num_heads, 1, d_head)
        K = self._split_heads(K, batch_size)  # (batch, num_heads, num_cnns, d_head)
        V = self._split_heads(V, batch_size)  # (batch, num_heads, num_cnns, d_head)

        # ── Attention scores ─────────────────────────────────────────────────
        # (batch, num_heads, 1, d_head) · (batch, num_heads, d_head, num_cnns)
        attn_logits = tf.matmul(Q, K, transpose_b=True)  # (batch, num_heads, 1, num_cnns)
        attn_logits = attn_logits / self.scale
        attn_weights = tf.nn.softmax(attn_logits, axis=-1)

        attn_weights_dropped = self.dropout_layer(attn_weights, training=training)

        # ── Weighted sum ─────────────────────────────────────────────────────
        # (batch, num_heads, 1, num_cnns) · (batch, num_heads, num_cnns, d_head)
        attended = tf.matmul(attn_weights_dropped, V)  # (batch, num_heads, 1, d_head)

        # ── Merge heads ──────────────────────────────────────────────────────
        attended = tf.squeeze(attended, axis=2)  # (batch, num_heads, d_head)
        attended = tf.reshape(
            attended, (batch_size, self.d_model)
        )  # (batch, d_model)
        attended = self.W_o(attended)  # (batch, d_model)
        attended = self.layer_norm(attended)

        # Attention weights for interpretability: (batch, num_heads, num_cnns)
        weights_out = tf.squeeze(attn_weights, axis=2)

        return attended, weights_out

    def _split_heads(self, x, batch_size):
        """(batch, seq, d_model) → (batch, num_heads, seq, d_head)"""
        seq_len = tf.shape(x)[1]
        x = tf.reshape(x, (batch_size, seq_len, self.num_heads, self.d_head))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def get_config(self):
        config = super().get_config()
        config.update({
            'd_model': self.d_model,
            'num_heads': self.num_heads,
            'dropout': self.attn_dropout,
        })
        return config


# ═══════════════════════════════════════════════════════════════════════════════
# Predictor
# ═══════════════════════════════════════════════════════════════════════════════

class EnsemblePredictorFeaturesAttention(EnsemblePredictorBase):
    """Feature-level cross-attention ensemble (matches best_model_10)."""

    # ── Initialization ──────────────────────────────────────────────────────

    def _init_fields(self):
        super()._init_fields()
        attn = self.config['attention_config']
        self.d_model = attn['d_model']
        self.num_heads = attn['num_heads']
        self.attn_dropout = attn['dropout']
        self.classical_normalizer = None
        self.attention_layer = None

    def _load_pretrained_models(self):
        """Load pretrained models and extract feature sub-models (GAP output)."""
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

            feature_dim = feature_model.output_shape[-1]
            print(f"  [{model_cfg['name']}] feature dim = {feature_dim}")

    # ── Model graph ─────────────────────────────────────────────────────────

    def _build_ensemble_model(self):
        image_input = Input(shape=self.input_shape, name='image_input')

        num_classical = len(self.classical_algorithms)
        has_classical = num_classical > 0

        assert has_classical, (
            "EnsemblePredictorFeaturesAttention requires classical "
            "metrics (classical_algorithms) to generate the attention query."
        )

        classical_input = Input(
            shape=(num_classical,), name='classical_metrics_input'
        )

        # ── 1. Extract + project features from each CNN ──────────────────────
        feature_projected = []     # each (batch, d_model)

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

            # Project each CNN to d_model, then LayerNorm (no pre-projection LN).
            projected = Dense(
                self.d_model,
                kernel_initializer='he_normal',
                name=f'cnn_proj_{model_name}'
            )(features)
            projected = LayerNormalization(
                name=f'cnn_proj_ln_{model_name}'
            )(projected)
            feature_projected.append(projected)

        # Stack projections: (batch, num_cnns, d_model)
        cnn_stacked = Lambda(
            lambda tensors: tf.stack(tensors, axis=1),
            name='cnn_features_stack'
        )(feature_projected)

        # ── 2. Normalize classical metrics (no clip) ─────────────────────────
        self.classical_normalizer = Normalization(
            axis=-1, name='classical_normalization'
        )
        classical_norm = self.classical_normalizer(classical_input)

        # ── 3. Multi-Head Cross-Attention ────────────────────────────────────
        self.attention_layer = FeatureCrossAttention(
            d_model=self.d_model,
            num_heads=self.num_heads,
            dropout=self.attn_dropout,
            name='feature_cross_attention'
        )
        attended_features, attn_weights = self.attention_layer(
            [cnn_stacked, classical_norm]
        )

        # ── 4. Final MLP: Dense → LayerNorm → GELU → Dropout ─────────────────
        mlp_input = Concatenate(name='mlp_input_concat')(
            [attended_features, classical_norm]
        )

        x = mlp_input
        for i, (units, dropout_rate) in enumerate(
            zip(self.mlp_dense, self.mlp_dropout)
        ):
            x = Dense(
                units, kernel_initializer='he_normal',
                name=f'mlp_dense_{i}'
            )(x)
            x = LayerNormalization(name=f'mlp_ln_{i}')(x)
            x = Activation('gelu', name=f'mlp_gelu_{i}')(x)
            x = Dropout(dropout_rate, name=f'mlp_dropout_{i}')(x)

        output = Dense(
            self.mlp_output_units,
            kernel_initializer='he_normal',
            name='quality_score_output'
        )(x)

        self.model = Model(
            inputs=[image_input, classical_input],
            outputs=output,
            name='ensemble_features_attention_predictor'
        )

        self.attention_weights_model = Model(
            inputs=[image_input, classical_input],
            outputs=attn_weights,
            name='feature_attention_weights_extractor'
        )

    # ── Public methods ──────────────────────────────────────────────────────

    def adapt_normalizer(self, features_data):
        """Adapt the classical Normalization layer (classical metrics only)."""
        if self.classical_normalizer is not None:
            self.classical_normalizer.adapt(features_data)
            print(f"Classical normalizer adapted on {len(features_data)} samples")
            print(f"  Mean: {self.classical_normalizer.mean.numpy()}")
            print(f"  Variance: {self.classical_normalizer.variance.numpy()}")

    def get_attention_weights(self, data):
        return self.attention_weights_model.predict(data, verbose=0)

    def _print_architecture_info(self) -> None:
        dims = [m['model'].output_shape[-1] for m in self.pretrained_models]
        print(f"Feature dimensions per CNN: {dims}")
        print(f"d_model: {self.d_model}, num_heads: {self.num_heads}")
        print("Architecture: FEATURE-LEVEL CROSS-ATTENTION "
              "(proj→LN, query=classics, K/V=GAP features) → MLP → score")

    def predict_single_image_with_weights(self, image_path):
        img, metrics_array = self._load_image_and_metrics(image_path)
        data = (img, metrics_array)
        score = float(self.model.predict(data, verbose=0)[0, 0])
        weights = self.attention_weights_model.predict(data, verbose=0)[0]

        weight_dict = {}
        for h in range(weights.shape[0]):
            weight_dict[f'head_{h}'] = {
                info['name']: float(weights[h, c])
                for c, info in enumerate(self.pretrained_models)
            }
        return score, weight_dict

    @classmethod
    def load_for_inference(cls, model_path):
        return super().load_for_inference(
            model_path,
            custom_objects={'FeatureCrossAttention': FeatureCrossAttention},
        )

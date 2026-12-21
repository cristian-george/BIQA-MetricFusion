import keras
from keras import ops as K

from util.tf_metrics import (core_mse, core_plcc, core_huber, core_ccc,
                             core_monotonicity,
                             core_weighted_mse, core_weighted_plcc,
                             core_weighted_huber, core_weighted_ccc,
                             split_scores_weights)


class MSEPLCCLoss(keras.losses.Loss):
    """
    Combined MSE + PLCC Loss

        L = α · MSE(y, ŷ) + (1 - α) · L_PLCC(y, ŷ),
        where L_PLCC(y, ŷ) = 1 - PLCC(y, ŷ).

    Ensures both point-wise accuracy and high linear correlation.
    One of the most effective composite losses for IQA regression.

    Args:
        alpha: MSE weight (default 0.5).
    """

    def __init__(self, alpha=0.5, name="mse_plcc_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha = alpha

    def call(self, y_true, y_pred):
        y_true = K.cast(K.reshape(y_true, [-1]), "float32")
        y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

        mse_loss = core_mse(y_true, y_pred)
        plcc_loss = 1.0 - core_plcc(y_true, y_pred)

        return self.alpha * mse_loss + (1 - self.alpha) * plcc_loss

    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha})
        return config


class HuberPLCCLoss(keras.losses.Loss):
    """
    Combined Huber + PLCC Loss.

        L = α · Huber_δ(y, ŷ) + (1 - α) · L_PLCC(y, ŷ),
        where L_PLCC(y, ŷ) = 1 - PLCC(y, ŷ).

    More robust to outlier MOS annotations than MSEPLCCLoss.

    Args:
        alpha: Huber weight (default 0.5).
        delta: Huber transition point (default 1.0).
    """

    def __init__(self, alpha=0.5, delta=1.0, name="huber_plcc_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha = alpha
        self.delta = delta

    def call(self, y_true, y_pred):
        y_true = K.cast(K.reshape(y_true, [-1]), "float32")
        y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

        huber_loss = core_huber(y_true, y_pred, self.delta)
        plcc_loss = 1.0 - core_plcc(y_true, y_pred)

        return self.alpha * huber_loss + (1 - self.alpha) * plcc_loss

    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha, "delta": self.delta})
        return config


class CCCLoss(keras.losses.Loss):
    """
    Concordance Correlation Coefficient Loss.

        L = 1 - CCC(y, ŷ)

    CCC = 2 * cov(y, ŷ) / (σ²_y + σ²_ŷ + (μ_y - μ_ŷ)²)

    Unlike PLCC, CCC also penalizes scale and location bias — a model
    that predicts a perfect linear trend but with wrong mean/variance
    will still incur loss.
    """

    def __init__(self, name="ccc_loss", **kwargs):
        super().__init__(name=name, **kwargs)

    def call(self, y_true, y_pred):
        y_true = K.cast(K.reshape(y_true, [-1]), "float32")
        y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

        epsilon = keras.config.epsilon()

        mean_true = K.mean(y_true)
        mean_pred = K.mean(y_pred)

        var_true = K.var(y_true) + epsilon
        var_pred = K.var(y_pred) + epsilon

        numerator = 2.0 * K.mean((y_true - mean_true) * (y_pred - mean_pred))
        denominator = var_true + var_pred + K.square(mean_true - mean_pred)

        ccc = numerator / denominator
        return 1.0 - ccc


class CCCRankLoss(keras.losses.Loss):
    """
    Combined CCC + Monotonicity Loss for IQA (no explicit fidelity term).

        L = α · (1 − CCC(y, ŷ))   # linear correlation + scale/shift → PLCC, calibration
          + (1 − α) · Rank_τ(y, ŷ)  # pairwise monotonicity           → SROCC

    Leaner sibling of HuberCCCRankLoss. Unlike PLCC, CCC is *not* scale/shift
    invariant — its (μ_y − μ_ŷ)² and σ²_ŷ terms already pull the prediction onto
    the MOS scale — so a separate Huber/MSE fidelity term is largely redundant and
    is dropped here. What you give up relative to the three-term loss is the only
    per-sample, batch-size-independent gradient: CCC and Rank are both batch/pairwise
    statistics, so early-training scale anchoring is softer and CCC is noisier on
    small batches. Prefer HuberCCCRankLoss if the backbone is frozen with a small
    batch size and you want a strong, well-conditioned point-wise anchor.

    Args:
        alpha: CCC weight; (1 − alpha) weights the ranking term (default 0.5).
        tau:   ranking temperature; smaller = sharper ordering pressure (default 1.0).
    """

    def __init__(self, alpha=0.5, tau=1.0, name="ccc_rank_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha = alpha
        self.tau = tau

    def call(self, y_true, y_pred):
        y_true = K.cast(K.reshape(y_true, [-1]), "float32")
        y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

        ccc_loss = 1.0 - core_ccc(y_true, y_pred)
        rank_loss = core_monotonicity(y_true, y_pred, self.tau)

        return self.alpha * ccc_loss + (1 - self.alpha) * rank_loss

    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha, "tau": self.tau})
        return config


# ---------------------------------------------------------------------------
# Weighted variants — sample_weight is injected into the statistical formula
# rather than applied post-hoc, making them compatible with batch-statistic
# losses (CCC, PLCC) where per-sample Keras weighting has no effect.
#
# When sample_weight is None, each class reduces to its unweighted counterpart.
# ---------------------------------------------------------------------------


class WeightedMSEPLCCLoss(keras.losses.Loss):
    """
    Sample-weighted Combined MSE + PLCC Loss.

        L = α · wMSE(y, ŷ, w) + (1 - α) · (1 − wPLCC(y, ŷ, w))

    Weighted counterpart of MSEPLCCLoss with the same convex-combination
    parametrisation and loss scale.

    Args:
        alpha: MSE weight (default 0.5).

    Weights are expected to be stacked with scores in y_true as [score, weight].
    If y_true is 1D, uniform weights are used (equivalent to unweighted MSE+PLCC).
    """

    def __init__(self, alpha=0.5, name="weighted_mse_plcc_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha = alpha

    def call(self, y_true, y_pred):
        scores, w = split_scores_weights(y_true)
        y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

        mse_loss = core_weighted_mse(scores, y_pred, w)
        plcc_loss = 1.0 - core_weighted_plcc(scores, y_pred, w)

        return self.alpha * mse_loss + (1 - self.alpha) * plcc_loss

    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha})
        return config


class WeightedHuberPLCCLoss(keras.losses.Loss):
    """
    Sample-weighted Combined Huber + PLCC Loss.

        L = α · wHuber_δ(y, ŷ, w) + (1 - α) · (1 − wPLCC(y, ŷ, w))

    Weighted counterpart of HuberPLCCLoss with the same convex-combination
    parametrisation and loss scale.

    Args:
        alpha: Huber weight (default 0.5).
        delta: Huber transition point (default 1.0).

    Weights are expected to be stacked with scores in y_true as [score, weight].
    If y_true is 1D, uniform weights are used (equivalent to unweighted Huber+PLCC).
    """

    def __init__(self, alpha=0.5, delta=1.0, name="weighted_huber_plcc_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha = alpha
        self.delta = delta

    def call(self, y_true, y_pred):
        scores, w = split_scores_weights(y_true)
        y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

        huber_loss = core_weighted_huber(scores, y_pred, w, self.delta)
        plcc_loss = 1.0 - core_weighted_plcc(scores, y_pred, w)

        return self.alpha * huber_loss + (1 - self.alpha) * plcc_loss

    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha, "delta": self.delta})
        return config


class WeightedCCCLoss(keras.losses.Loss):
    """
    Sample-weighted Concordance Correlation Coefficient Loss.

        L = 1 − wCCC(y, ŷ, w)

    wCCC = 2 · Σᵢ wᵢ(yᵢ − μʷ_y)(ŷᵢ − μʷ_ŷ) / (σ²ʷ_y + σ²ʷ_ŷ + (μʷ_y − μʷ_ŷ)²),
    where μʷ and σ²ʷ are the weighted mean and variance (w normalised to sum 1).
    Rare extreme-MOS samples receive higher weight and pull the weighted
    statistics further, penalising mispredictions on them more heavily.

    Weighted counterpart of CCCLoss with the same loss scale.

    Weights are expected to be stacked with scores in y_true as [score, weight].
    If y_true is 1D, uniform weights are used (equivalent to unweighted CCC).
    """

    def __init__(self, name="weighted_ccc_loss", **kwargs):
        super().__init__(name=name, **kwargs)

    def call(self, y_true, y_pred):
        scores, w = split_scores_weights(y_true)
        y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

        ccc = core_weighted_ccc(scores, y_pred, w)
        return 1.0 - ccc

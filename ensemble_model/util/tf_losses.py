"""
IQA loss functions (keras.losses.Loss subclasses) + a config resolver.

    - CCCLoss       1 - CCC (Concordance Correlation Coefficient)
    - MSEPLCCLoss   alpha*MSE + (1 - alpha)*(1 - PLCC)

plus the keras built-ins ``mse`` / ``mae`` / ``huber`` via the registry.
Pick one with ``get_loss_from_config`` (a string name, or a dict
``{"name": ..., <params>}``).
"""

import keras
from keras import ops as K

from util.tf_metrics import core_mse, core_plcc, core_huber


class CCCLoss(keras.losses.Loss):
    """Concordance Correlation Coefficient loss: ``1 - CCC``.

    Penalizes scale/location bias in addition to linear correlation.
    """

    def __init__(self, name="ccc_loss", **kwargs):
        super().__init__(name=name, **kwargs)

    def call(self, y_true, y_pred):
        y_true = K.cast(K.reshape(y_true, [-1]), "float32")
        y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

        epsilon = keras.config.epsilon()
        mean_true, mean_pred = K.mean(y_true), K.mean(y_pred)
        var_true, var_pred = K.var(y_true) + epsilon, K.var(y_pred) + epsilon

        numerator = 2.0 * K.mean((y_true - mean_true) * (y_pred - mean_pred))
        denominator = var_true + var_pred + K.square(mean_true - mean_pred)
        return 1.0 - numerator / denominator


class MSEPLCCLoss(keras.losses.Loss):
    """Combined loss: ``alpha*MSE + (1 - alpha)*(1 - PLCC)`` (``alpha`` in [0, 1])."""

    def __init__(self, alpha=0.5, name="mse_plcc_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha = alpha

    def call(self, y_true, y_pred):
        y_true = K.cast(K.reshape(y_true, [-1]), "float32")
        y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")
        mse = core_mse(y_true, y_pred)
        plcc_loss = 1.0 - core_plcc(y_true, y_pred)
        return self.alpha * mse + (1.0 - self.alpha) * plcc_loss

    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha})
        return config


class HuberPLCCLoss(keras.losses.Loss):
    """Combined loss ``alpha*Huber_delta + (1 - alpha)*(1 - PLCC)``.

    Like MSEPLCCLoss but with a Huber point-wise term, so it is more robust to
    outlier MOS annotations.
    """

    def __init__(self, alpha=0.5, delta=1.0, name="huber_plcc_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.alpha = alpha
        self.delta = delta

    def call(self, y_true, y_pred):
        y_true = K.cast(K.reshape(y_true, [-1]), "float32")
        y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")
        huber = core_huber(y_true, y_pred, self.delta)
        plcc_loss = 1.0 - core_plcc(y_true, y_pred)
        return self.alpha * huber + (1.0 - self.alpha) * plcc_loss

    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha, "delta": self.delta})
        return config


# Registry: config name -> (class, {param: default})
_LOSS_REGISTRY = {
    'mse': (keras.losses.MeanSquaredError, {}),
    'mae': (keras.losses.MeanAbsoluteError, {}),
    'huber': (keras.losses.Huber, {'delta': 1.0}),
    'ccc': (CCCLoss, {}),
    'mse_plcc': (MSEPLCCLoss, {'alpha': 0.5}),
    'huber_plcc': (HuberPLCCLoss, {'alpha': 0.5, 'delta': 1.0}),
}


def get_loss_from_config(loss_cfg):
    """Instantiate a loss from a string name or a ``{"name", <params>}`` dict."""
    if isinstance(loss_cfg, str):
        name, params = loss_cfg, {}
    elif isinstance(loss_cfg, dict):
        name = loss_cfg['name']
        params = {k: v for k, v in loss_cfg.items() if k != 'name'}
    else:
        raise ValueError(
            f"Loss config must be a string or a dict with a 'name' key, "
            f"got {type(loss_cfg).__name__}."
        )

    entry = _LOSS_REGISTRY.get(name)
    if entry is None:
        raise ValueError(
            f"Unknown loss '{name}'. Available: {list(_LOSS_REGISTRY.keys())}"
        )
    cls, defaults = entry
    return cls(**{**defaults, **params})

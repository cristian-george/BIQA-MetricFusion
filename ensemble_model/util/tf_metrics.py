import keras
from keras import ops as K


# ---------------------------------------------------------------------------
# Core math — shared by the metrics below and by util/tf_losses.py.
# All expect already flat float32 tensors.
# ---------------------------------------------------------------------------

def core_mse(y_true, y_pred):
    return K.mean(K.square(y_pred - y_true))


def core_plcc(y_true, y_pred):
    epsilon = keras.config.epsilon()

    centered_true = y_true - K.mean(y_true)
    centered_pred = y_pred - K.mean(y_pred)

    std_true = K.sqrt(K.var(y_true) + epsilon)
    std_pred = K.sqrt(K.var(y_pred) + epsilon)

    return K.mean(centered_true * centered_pred) / (std_true * std_pred)


def core_huber(y_true, y_pred, delta=1.0):
    error = K.abs(y_pred - y_true)

    quadratic = K.minimum(error, delta)
    linear = error - quadratic

    return K.mean(0.5 * K.square(quadratic) + delta * linear)


# ---------------------------------------------------------------------------
# Keras-compatible metrics
# ---------------------------------------------------------------------------

def plcc(y_true, y_pred):
    """Pearson Linear Correlation Coefficient"""
    y_true = K.cast(K.reshape(y_true, [-1]), "float32")
    y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")
    return core_plcc(y_true, y_pred)


def srcc(y_true, y_pred):
    """Spearman Rank Correlation Coefficient"""

    def rank(x):
        n = K.shape(x)[0]

        x_expanded_1 = K.tile(K.reshape(x, [1, -1]), [n, 1])
        x_expanded_2 = K.tile(K.reshape(x, [-1, 1]), [1, n])

        less_than = K.sum(K.cast(x_expanded_1 < x_expanded_2, "float32"), axis=1)
        equal_to = K.sum(K.cast(K.abs(x_expanded_1 - x_expanded_2) < 1e-6, "float32"), axis=1)

        x = less_than + (equal_to - 1) * 0.5 + 1
        return x

    return plcc(rank(y_true), rank(y_pred))


def krcc(y_true, y_pred):
    """Kendall Rank Correlation Coefficient (tau-a)"""
    y_true = K.cast(K.reshape(y_true, [-1]), "float32")
    y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

    epsilon = keras.config.epsilon()
    n = K.shape(y_true)[0]

    yt_diff = K.expand_dims(y_true, 1) - K.expand_dims(y_true, 0)
    yp_diff = K.expand_dims(y_pred, 1) - K.expand_dims(y_pred, 0)

    concordance = K.sign(yt_diff) * K.sign(yp_diff)
    sum_concordance = K.sum(concordance)

    total_pairs = K.cast(n * (n - 1), "float32")

    return sum_concordance / (total_pairs + epsilon)


def mse(y_true, y_pred):
    y_true = K.cast(K.reshape(y_true, [-1]), "float32")
    y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")
    return core_mse(y_true, y_pred)


def rmse(y_true, y_pred):
    y_true = K.cast(K.reshape(y_true, [-1]), "float32")
    y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")
    return K.sqrt(core_mse(y_true, y_pred))


def mae(y_true, y_pred):
    y_true = K.cast(K.reshape(y_true, [-1]), "float32")
    y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")
    return K.mean(K.abs(y_pred - y_true))


def huber(y_true, y_pred):
    y_true = K.cast(K.reshape(y_true, [-1]), "float32")
    y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")
    return core_huber(y_true, y_pred, delta=1.0)


# ========================  Metrics registry  ==============================

_TF_METRICS_REGISTRY = {
    'plcc': plcc,
    'srcc': srcc,
    'krcc': krcc,
    'mae': mae,
    'rmse': rmse,
    'mse': mse,
    'huber': huber,
}


def get_tf_metrics_from_config(metric_names):
    """Resolve metric-name strings to keras metric functions (defaults to ["plcc"])."""
    if not metric_names:
        return [plcc]

    metrics = []
    for name in metric_names:
        fn = _TF_METRICS_REGISTRY.get(name)
        if fn is None:
            raise ValueError(
                f"Unknown metric '{name}'. "
                f"Available: {list(_TF_METRICS_REGISTRY.keys())}")
        metrics.append(fn)
    return metrics

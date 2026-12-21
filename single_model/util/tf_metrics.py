import keras
from keras import ops as K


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


def core_ccc(y_true, y_pred):
    epsilon = keras.config.epsilon()

    mean_true = K.mean(y_true)
    mean_pred = K.mean(y_pred)

    var_true = K.var(y_true) + epsilon
    var_pred = K.var(y_pred) + epsilon

    numerator = 2.0 * K.mean((y_true - mean_true) * (y_pred - mean_pred))
    denominator = var_true + var_pred + K.square(mean_true - mean_pred)

    return numerator / denominator


def core_monotonicity(y_true, y_pred, tau=1.0):
    """Smooth pairwise ranking penalty (RankNet-style).

    For every ordered pair (i, j) with y_true_i != y_true_j, penalises
    predictions that disagree with the ground-truth ordering. Directly
    targets rank correlation (SROCC), which point-wise and linear-correlation
    losses only optimise indirectly. Returns ~0 when all targets are equal.

    tau is a temperature: smaller values sharpen the ordering pressure.
    """
    epsilon = keras.config.epsilon()

    diff_true = K.reshape(y_true, [-1, 1]) - K.reshape(y_true, [1, -1])
    diff_pred = K.reshape(y_pred, [-1, 1]) - K.reshape(y_pred, [1, -1])

    sign = K.sign(diff_true)
    mask = K.cast(K.not_equal(sign, 0.0), "float32")

    penalty = K.softplus(-sign * diff_pred / tau)
    return K.sum(mask * penalty) / (K.sum(mask) + epsilon)


def _extract_scores(y_true):
    """Extract scores from y_true, discarding sample weights if present.

    When using weighted losses, y_true is [score, weight] per sample (shape [batch, 2]).
    Otherwise, y_true is a plain score tensor.
    """
    y_true = K.cast(y_true, "float32")
    if len(y_true.shape) == 2 and y_true.shape[-1] == 2:
        return y_true[:, 0]
    return K.reshape(y_true, [-1])


def split_scores_weights(y_true):
    """Split y_true into (scores, weights) with weights normalised to sum to 1.

    When weighted, y_true is [score, weight] per sample (shape [batch, 2]).
    Otherwise weights default to uniform (1/n), which reduces the weighted
    losses to their unweighted counterparts.
    """
    y_true = K.cast(y_true, "float32")
    if len(y_true.shape) == 2 and y_true.shape[-1] == 2:
        scores = y_true[:, 0]
        w = y_true[:, 1]
        w = w / K.sum(w)
    else:
        scores = K.reshape(y_true, [-1])
        n = K.cast(K.shape(scores)[0], "float32")
        w = K.ones_like(scores) / n
    return scores, w


def mse(y_true, y_pred):
    y_true = _extract_scores(y_true)
    y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

    return core_mse(y_true, y_pred)


def rmse(y_true, y_pred):
    y_true = _extract_scores(y_true)
    y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

    return K.sqrt(core_mse(y_true, y_pred))


def plcc(y_true, y_pred):
    y_true = _extract_scores(y_true)
    y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

    return core_plcc(y_true, y_pred)


def huber(y_true, y_pred):
    y_true = _extract_scores(y_true)
    y_pred = K.cast(K.reshape(y_pred, [-1]), "float32")

    return core_huber(y_true, y_pred, delta=1.0)


# ---------------------------------------------------------------------------
# Weighted core functions
# All expect already-preprocessed flat float32 tensors and a weight vector
# w that sums to 1 (i.e. normalised probabilities, not raw counts).
# ---------------------------------------------------------------------------

def core_weighted_mse(y_true, y_pred, w):
    return K.sum(w * K.square(y_pred - y_true))


def core_weighted_plcc(y_true, y_pred, w):
    epsilon = keras.config.epsilon()

    mean_true = K.sum(w * y_true)
    mean_pred = K.sum(w * y_pred)

    centered_true = y_true - mean_true
    centered_pred = y_pred - mean_pred

    std_true = K.sqrt(K.sum(w * K.square(centered_true)) + epsilon)
    std_pred = K.sqrt(K.sum(w * K.square(centered_pred)) + epsilon)

    return K.sum(w * centered_true * centered_pred) / (std_true * std_pred)


def core_weighted_huber(y_true, y_pred, w, delta=1.0):
    error = K.abs(y_pred - y_true)

    quadratic = K.minimum(error, delta)
    linear = error - quadratic

    return K.sum(w * (0.5 * K.square(quadratic) + delta * linear))


def core_weighted_ccc(y_true, y_pred, w):
    epsilon = keras.config.epsilon()

    mean_true = K.sum(w * y_true)
    mean_pred = K.sum(w * y_pred)

    var_true = K.sum(w * K.square(y_true - mean_true)) + epsilon
    var_pred = K.sum(w * K.square(y_pred - mean_pred)) + epsilon

    numerator = 2.0 * K.sum(w * (y_true - mean_true) * (y_pred - mean_pred))
    denominator = var_true + var_pred + K.square(mean_true - mean_pred)

    return numerator / denominator

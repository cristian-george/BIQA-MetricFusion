import numpy as np
import scipy


def plcc(x, y):
    return scipy.stats.pearsonr(x, y)[0]


def srcc(x, y):
    return scipy.stats.spearmanr(x, y)[0]


def krcc(x, y):
    return scipy.stats.kendalltau(x, y)[0]


def mse(x, y):
    return np.mean(np.square(x - y))


def rmse(x, y):
    return np.sqrt(np.mean(np.square(x - y)))


def mae(x, y):
    return np.mean(np.abs(x - y))


def compute_metrics(y_true, y_pred, verbose=True):
    PLCC = np.round(plcc(y_true, y_pred), 3)
    SRCC = np.round(srcc(y_true, y_pred), 3)
    KRCC = np.round(krcc(y_true, y_pred), 3)

    MSE = np.round(mse(y_true, y_pred), 3)
    RMSE = np.round(rmse(y_true, y_pred), 3)
    MAE = np.round(mae(y_true, y_pred), 3)

    if verbose:
        print(f"PLCC: {PLCC}  "
              f"SRCC: {SRCC}  "
              f"KRCC: {KRCC}  "
              f"MSE: {MSE}   "
              f"RMSE: {RMSE}  "
              f"MAE: {MAE}")

    return PLCC, SRCC, KRCC, MSE, RMSE, MAE


def compute_mean_std(values, verbose=True):
    mean = np.mean(values)
    std = np.std(values)

    if verbose:
        print(f"mean: {mean:.4f}")
        print(f"std deviation: {std:.4f}")

    return mean, std


# ========================  Metrics registry  ==============================

_NP_METRICS_REGISTRY = {
    'plcc': plcc,
    'srcc': srcc,
    'krcc': krcc,
    'mse': mse,
    'mae': mae,
    'rmse': rmse,
}


def get_np_metrics_from_config(metric_names):
    """Resolve metric-name strings to ``(name, fn)`` pairs (defaults to ["plcc"])."""
    if not metric_names:
        metric_names = ['plcc']

    metrics = []
    for name in metric_names:
        fn = _NP_METRICS_REGISTRY.get(name)
        if fn is None:
            raise ValueError(
                f"Unknown metric '{name}'. "
                f"Available: {list(_NP_METRICS_REGISTRY.keys())}")
        metrics.append((name, fn))
    return metrics

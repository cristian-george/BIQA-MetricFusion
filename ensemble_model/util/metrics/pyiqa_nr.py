"""
Deep-learning NR-IQA metrics via pyiqa (chaofengc/IQA-PyTorch).

Requires ``torch`` + ``pyiqa``; models are lazy-loaded and cached.

    - niqe    — Natural Image Quality Evaluator (opinion-unaware)
    - clipiqa — CLIP-based IQA (zero-shot)
"""

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

try:
    import pyiqa as _pyiqa_lib
    _HAS_PYIQA = True
except ImportError:
    _HAS_PYIQA = False


_pyiqa_models = {}
_pyiqa_device = None


def _get_pyiqa_device():
    """Resolve the torch device once (CUDA if available, else CPU)."""
    global _pyiqa_device
    if _pyiqa_device is None:
        _pyiqa_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return _pyiqa_device


def _get_pyiqa_model(metric_name):
    """Lazy-load and cache a pyiqa metric model (weights downloaded on first use)."""
    if metric_name not in _pyiqa_models:
        _pyiqa_models[metric_name] = _pyiqa_lib.create_metric(
            metric_name, device=_get_pyiqa_device())
    return _pyiqa_models[metric_name]


PYIQA_NR_METRICS = ['niqe', 'clipiqa']
"""pyiqa NR-IQA metric names (no reference image needed)."""


def compute_pyiqa_metric(image_path, metric_name):
    """Compute one pyiqa NR-IQA metric for an image (raises if torch/pyiqa missing)."""
    if not (_HAS_TORCH and _HAS_PYIQA):
        raise ImportError(
            f"pyiqa metric '{metric_name}' requires torch + pyiqa: "
            "pip install torch pyiqa")
    score = _get_pyiqa_model(metric_name)(image_path)
    return float(score.item() if hasattr(score, 'item') else score)

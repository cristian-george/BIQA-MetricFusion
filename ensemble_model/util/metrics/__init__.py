"""
Unified NR-IQA metrics package.

Submodules:
- ``original``     — hand-crafted metrics (contrast, noise, sharpness, colorfulness)
- ``classical_nr`` — classical NR-IQA (blur_effect, sseq, gmlog, …)
- ``pyiqa_nr``     — deep-learning NR-IQA via pyiqa (niqe, clipiqa)
- ``registry``     — metric registry, polarity, unit-interval transforms, groups
- ``compute``      — compute / normalize / precompute API

    from util.metrics import compute_metrics, normalize_metrics, ALL_METRICS
    normed = normalize_metrics(compute_metrics("image.jpg", metrics=ALL_METRICS))
"""

# ── Re-export public API ─────────────────────────────────────────────────
from util.metrics.registry import (                         # noqa: F401
    ORIGINAL_METRICS,
    CLASSICAL_NR_METRICS,
    CLASSICAL_NR_METRICS_COMPACT,
    ALL_CLASSICAL_METRICS,
    ALL_METRICS,
    GMLOG_FEATURES,
    PYIQA_NR_METRICS,
    LOWER_IS_BETTER_METRICS,
)

from util.metrics.compute import (                          # noqa: F401
    compute_metrics,
    normalize_metrics,
    precompute_for_dataset,
)

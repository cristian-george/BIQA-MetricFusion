"""
Metric registry: maps each metric name to its compute function, input kind,
polarity, and unit-interval transform, plus convenience metric groups.
Purely declarative — no image loading or computation here.
"""

import numpy as np

from util.metrics.original import (
    contrast_rms,
    noise_wavelet_mad,
    sharpness_tenengrad,
    colorfulness_lab,
)
from util.metrics.classical_nr import (
    variance_of_laplacian,
    blur_effect_metric,
    brenner_focus,
    nanda_cutler_contrast,
    dom_sharpness,
    sseq_spatial_entropy,
    sseq_spectral_entropy,
    gmlog_energy,
)
from util.metrics.pyiqa_nr import (
    PYIQA_NR_METRICS,
    compute_pyiqa_metric,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Polarity
# ═══════════════════════════════════════════════════════════════════════════════
#   +1  = higher value → better quality  (most metrics)
#   -1  = lower  value → better quality  (distortion scores)
#    0  = neutral / distribution feature  (gmlog histogram bins)

_METRIC_POLARITY = {
    # Original
    'contrast':              +1,
    'noise':                 -1,   # more noise = worse
    'sharpness':             +1,
    'colorfulness':          +1,
    # Classical NR-IQA
    'variance_of_laplacian': +1,
    'blur_effect':           -1,   # higher = more blur = worse
    'brenner_focus':         +1,
    'nanda_cutler_contrast': +1,
    'dom_sharpness':         +1,
    'sseq_spatial_entropy':  +1,
    'sseq_spectral_entropy': +1,
    'gmlog_energy':          +1,
    # pyiqa
    'niqe':    -1,   # distortion score
    'clipiqa': +1,
}

# GM-LOG histogram features are distributions (neutral polarity)
for _gf in ([f'gmlog_ng_{i}' for i in range(10)]
          + [f'gmlog_nl_{i}' for i in range(10)]
          + [f'gmlog_qg_{i}' for i in range(10)]
          + [f'gmlog_ql_{i}' for i in range(10)]):
    _METRIC_POLARITY[_gf] = 0

LOWER_IS_BETTER_METRICS = [
    name for name, pol in _METRIC_POLARITY.items() if pol == -1
]
"""Metrics where lower values indicate better quality:
``noise``, ``blur_effect``, ``niqe``.
"""


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Unit-interval transforms
# ═══════════════════════════════════════════════════════════════════════════════
# Maps every scalar metric to (0, 1) with higher = better quality.
# No dataset statistics are needed.
#
#   higher-is-better (polarity +1):  x / (1 + x)   ∈ [0, 1)
#   lower-is-better  (polarity -1):  1 / (1 + x)   ∈ (0, 1]
#   neutral          (polarity  0):  left unchanged (distribution bins)

def _pos_to_unit(x):
    """Map [0, ∞) → [0, 1) via ``x/(1+x)``.  Monotonically increasing."""
    x = max(0.0, float(x))
    return x / (1.0 + x)


def _neg_to_unit(x):
    """Map [0, ∞) → (0, 1] via ``1/(1+x)``.  Monotonically decreasing."""
    x = max(0.0, float(x))
    return 1.0 / (1.0 + x)


UNIT_TRANSFORM = {
    # Original
    'contrast':              _pos_to_unit,
    'noise':                 _neg_to_unit,
    'sharpness':             _pos_to_unit,
    'colorfulness':          _pos_to_unit,
    # Classical NR-IQA
    'variance_of_laplacian': _pos_to_unit,
    'blur_effect':           _neg_to_unit,
    'brenner_focus':         _pos_to_unit,
    'nanda_cutler_contrast': _pos_to_unit,
    'dom_sharpness':         _pos_to_unit,
    'sseq_spatial_entropy':  _pos_to_unit,
    'sseq_spectral_entropy': _pos_to_unit,
    'gmlog_energy':          _pos_to_unit,
    # pyiqa
    'niqe':    _neg_to_unit,   # lower-is-better (distortion score)
    'clipiqa': _pos_to_unit,   # higher-is-better
}
"""Bounded transform for every scalar metric.

Maps raw values to ``(0, 1)`` with *higher = better quality*.
GM-LOG histogram bins (polarity 0) are not included and are left
unchanged by ``normalize_metrics()``.
"""


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Metric registry
# ═══════════════════════════════════════════════════════════════════════════════

METRIC_REGISTRY = {
    # Original —— input_kind: 'Y' (linear luminance) or 'rgb' (sRGB [0,1])
    'contrast':    (lambda Y, **_: contrast_rms(Y),                'Y'),
    'noise':       (lambda Y, **_: noise_wavelet_mad(Y),           'Y'),
    'sharpness':   (lambda Y, **_: np.log1p(sharpness_tenengrad(Y)), 'Y'),
    'colorfulness': (lambda rgb, **_: colorfulness_lab(rgb),       'rgb'),
    # Classical NR-IQA —— input_kind: 'gray' (uint8 grayscale)
    'variance_of_laplacian': (lambda gray, **_: variance_of_laplacian(gray), 'gray'),
    'blur_effect':           (lambda gray, **_: blur_effect_metric(gray),    'gray'),
    'brenner_focus':         (lambda gray, **_: brenner_focus(gray),         'gray'),
    'nanda_cutler_contrast': (lambda gray, **_: nanda_cutler_contrast(gray), 'gray'),
    'dom_sharpness':         (lambda gray, **_: dom_sharpness(gray),         'gray'),
    'sseq_spatial_entropy':  (lambda gray, **_: sseq_spatial_entropy(gray),  'gray'),
    'sseq_spectral_entropy': (lambda gray, **_: sseq_spectral_entropy(gray), 'gray'),
    'gmlog_energy':          (lambda gray, **_: gmlog_energy(gray),          'gray'),
}
"""Maps metric name → ``(callable, input_kind)``.

``input_kind`` is one of:
    - ``'Y'``    — needs linear luminance (float64 2-D array)
    - ``'rgb'``  — needs sRGB (float32 H×W×3 in [0, 1])
    - ``'gray'`` — needs uint8 grayscale
    - ``'path'`` — needs the image file path (for pyiqa)
    - ``'gray_multi'`` — needs uint8 grayscale, returns dict of floats
"""

# GM-LOG histogram features (40 individual metrics)
_GMLOG_BINS_GM = 10
_GMLOG_BINS_LOG = 10
GMLOG_FEATURES = (
    [f'gmlog_ng_{i}' for i in range(_GMLOG_BINS_GM)]
    + [f'gmlog_nl_{i}' for i in range(_GMLOG_BINS_LOG)]
    + [f'gmlog_qg_{i}' for i in range(_GMLOG_BINS_GM)]
    + [f'gmlog_ql_{i}' for i in range(_GMLOG_BINS_LOG)]
)
"""All 40 GM-LOG feature names (marginals + independency distributions)."""

for _gm in GMLOG_FEATURES:
    METRIC_REGISTRY[_gm] = (
        lambda gray, _name=_gm, **_: None,  # placeholder — resolved in compute
        'gray_multi',
    )

# pyiqa metrics —— input_kind: 'path'
for _m in PYIQA_NR_METRICS:
    METRIC_REGISTRY[_m] = (
        lambda path, _name=_m, **_: compute_pyiqa_metric(path, _name),
        'path',
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  4. Convenience metric groups
# ═══════════════════════════════════════════════════════════════════════════════

ORIGINAL_METRICS = ['contrast', 'noise', 'sharpness', 'colorfulness']
"""The 4 original hand-crafted metrics (always available)."""

CLASSICAL_NR_METRICS = [
    'variance_of_laplacian', 'blur_effect', 'brenner_focus',
    'nanda_cutler_contrast', 'dom_sharpness',
    'sseq_spatial_entropy', 'sseq_spectral_entropy',
] + GMLOG_FEATURES
"""Classical NR-IQA metrics (7 scalar + 40 GM-LOG histogram features)."""

CLASSICAL_NR_METRICS_COMPACT = [
    'variance_of_laplacian', 'blur_effect', 'brenner_focus',
    'nanda_cutler_contrast', 'dom_sharpness',
    'sseq_spatial_entropy', 'sseq_spectral_entropy', 'gmlog_energy',
]
"""Classical NR-IQA metrics with GM-LOG as a single scalar (8 total)."""

ALL_CLASSICAL_METRICS = ORIGINAL_METRICS + CLASSICAL_NR_METRICS
"""Original + classical NR-IQA metrics (4 + 47 = 51)."""

ALL_METRICS = ALL_CLASSICAL_METRICS + PYIQA_NR_METRICS
"""Every metric (original + classical NR-IQA + pyiqa)."""

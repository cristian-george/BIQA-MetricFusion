"""
Classical NR-IQA metrics (adapted from ignaciohrdz/classical-iqa-python).

All functions in this module depend only on **numpy**, **OpenCV** and
optionally **scikit-image** (for ``blur_effect_metric``).  No GPU
dependencies.

Metrics
-------
- **variance_of_laplacian** — Blur detection (Pacheco et al. 2000)
- **blur_effect**           — Perceptual blur (Crete et al. 2007)
- **brenner_focus**         — Focus measure (Brenner et al. 1976)
- **nanda_cutler_contrast** — Neighbourhood contrast (Nanda & Cutler 2001)
- **dom_sharpness**         — Difference-of-Differences (Kumar et al. 2012)
- **sseq_spatial_entropy**  — Block-wise spatial entropy (Liu et al. 2014)
- **sseq_spectral_entropy** — Block-wise DCT spectral entropy (Liu et al. 2014)
- **gmlog_features**        — GM-LOG 40-dim histogram (Xue et al. 2014)
- **gmlog_energy**          — GM-LOG scalar energy (backward compat)
"""

import cv2
import numpy as np

try:
    from skimage.measure import blur_effect as _skimage_blur_effect

    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False


# ═══════════════════════════════════════════════════════════════════════════════
#  Blur / Focus
# ═══════════════════════════════════════════════════════════════════════════════

def variance_of_laplacian(gray):
    """Variance of Laplacian — a simple blur/focus detector; higher -> sharper
    (Pacheco et al. 2000). ``gray`` is a uint8 grayscale image."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def blur_effect_metric(gray):
    """Perceptual blur via ``skimage.measure.blur_effect`` (11-px kernel, Crete
    et al. 2007); returns [0, 1], lower -> sharper. Requires scikit-image."""
    if not _HAS_SKIMAGE:
        raise ImportError(
            "blur_effect_metric requires scikit-image: "
            "pip install scikit-image"
        )
    return float(_skimage_blur_effect(gray, h_size=11))


def brenner_focus(gray):
    """Brenner focus: mean of squared 2-px horizontal differences
    ``(I[x+2]-I[x])^2`` (Brenner 1976); higher -> sharper. Uses a global mean
    (not a per-patch sum) for size-invariance. ``gray`` is uint8 grayscale."""
    kernel = np.array([[0, 0, -1, 0, 1]], dtype=np.float64)
    diff = cv2.filter2D(gray.astype(np.float64), -1, kernel) ** 2
    return float(np.mean(diff))


# ═══════════════════════════════════════════════════════════════════════════════
#  Contrast
# ═══════════════════════════════════════════════════════════════════════════════

def nanda_cutler_contrast(gray):
    """Neighborhood contrast: mean |delta| to the 8 neighbors over the image
    (Nanda & Cutler 2001); higher -> more local contrast. Uses a global mean
    (not sum) for size-invariance. ``gray`` is uint8 grayscale."""
    gray_f = gray.astype(np.float64)
    filters = []
    for i in range(9):
        if i != 4:
            f = np.zeros(9, dtype=np.float64)
            f[i] = -1
            f[4] = 1
            filters.append(f.reshape(3, 3))
    diffs = np.stack([cv2.filter2D(gray_f, -1, f) for f in filters])
    return float(np.mean(np.abs(diffs)))


# ═══════════════════════════════════════════════════════════════════════════════
#  DOM Sharpness
# ═══════════════════════════════════════════════════════════════════════════════

def dom_sharpness(gray, median_size=3, window_size=5,
                  edge_thresh=1e-4, sharp_thresh=2, eps=1e-4):
    """DOM (Difference-of-Differences) sharpness in [0, 1]; higher -> sharper
    (Kumar et al. 2012). Ratio of sharp edge pixels to total edge pixels via a
    second-order difference on a median-filtered image. ``gray`` is uint8."""
    gray_f = gray.astype(np.float64)
    x_median = cv2.medianBlur(gray, median_size).astype(np.float64) / 255.0

    dom_filter = np.array([[1, 0, -2, 0, 1]], dtype=np.float64)
    contrast_filter = np.array([[-1, 1, 0]], dtype=np.float64)
    window_sum = np.ones((window_size, window_size), dtype=np.float64)
    smoothing = np.array([[0.5, 0, -0.5]], dtype=np.float64)

    dom_x = np.abs(cv2.filter2D(x_median, -1, dom_filter))
    dom_y = np.abs(cv2.filter2D(x_median, -1, dom_filter.T))

    contrast = np.abs(cv2.filter2D(gray_f, -1, contrast_filter)) / 255.0
    contrast_sum = cv2.filter2D(contrast, -1, window_sum) + 1.0 / 255.0

    edges_x = cv2.filter2D(gray_f, -1, smoothing)
    edges_y = cv2.filter2D(gray_f, -1, smoothing.T)
    edges_x = edges_x / (edges_x.max() + eps)
    edges_y = edges_y / (edges_y.max() + eps)

    s = 0.0
    for dom_i, edge_i in zip([dom_x, dom_y], [edges_x, edges_y]):
        dom_agg = cv2.filter2D(dom_i, -1, window_sum)
        sharpness_i = dom_agg / contrast_sum
        is_edge = (edge_i >= edge_thresh).astype(np.float64)
        is_sharp = (sharpness_i >= sharp_thresh).astype(np.float64)
        edge_sum = is_edge.sum()
        if edge_sum > 0:
            r_i = (is_sharp * is_edge).sum() / edge_sum
            s += r_i ** 2

    return float(np.sqrt(s) / np.sqrt(2))


# ═══════════════════════════════════════════════════════════════════════════════
#  SSEQ — Spatial / Spectral Entropy (Liu et al. 2014)
# ═══════════════════════════════════════════════════════════════════════════════

def _make_dct_matrix(n):
    """Build the N×N Type-II DCT basis matrix."""
    m = np.zeros((n, n), dtype=np.float64)
    m[0, :] = np.sqrt(1.0 / n)
    for row in range(1, n):
        for col in range(n):
            m[row, col] = np.sqrt(2.0 / n) * np.cos(
                np.pi * (2 * col + 1) * row / (2 * n)
            )
    return m


def sseq_spatial_entropy(gray, block_size=8, percentile=0.6):
    """SSEQ spatial entropy (Liu et al. 2014): per-block Shannon entropy,
    percentile-pooled; higher -> richer spatial structure. ``gray`` is uint8."""
    gray = gray.astype(np.float64)
    h, w = gray.shape
    h_c = h - (h % block_size)
    w_c = w - (w % block_size)
    gray = gray[:h_c, :w_c]

    entropies = []
    for y in range(0, h_c, block_size):
        for x in range(0, w_c, block_size):
            patch = gray[y:y + block_size, x:x + block_size].ravel().astype(int)
            counts = np.bincount(patch, minlength=256)
            p = counts / counts.sum()
            p = p[p > 0]
            entropies.append(float(-np.sum(p * np.log2(p))))

    if not entropies:
        return 0.0

    entropies = np.sort(entropies)
    n = len(entropies)
    start = int(n * 0.5 * (1 - percentile))
    end = int(n - n * 0.5 * (1 - percentile))
    pooled = entropies[start:end] if end > start else entropies

    return float(np.mean(pooled))


def sseq_spectral_entropy(gray, block_size=8, percentile=0.6, eps=1e-5):
    """SSEQ spectral entropy (Liu et al. 2014): per-block DCT (DC dropped),
    Shannon entropy of the normalized energy, percentile-pooled. ``gray`` uint8."""
    gray = gray.astype(np.float64)
    h, w = gray.shape
    h_c = h - (h % block_size)
    w_c = w - (w % block_size)
    gray = gray[:h_c, :w_c]

    M = _make_dct_matrix(block_size)
    M_T = M.T

    entropies = []
    for y in range(0, h_c, block_size):
        for x in range(0, w_c, block_size):
            patch = gray[y:y + block_size, x:x + block_size]
            dct_block = M @ patch @ M_T
            dct_block[0, 0] = eps
            energy = dct_block ** 2
            p = energy / (energy.sum() + eps)
            p[p == 0] = eps
            entropies.append(float(-np.sum(p * np.log2(p))))

    if not entropies:
        return 0.0

    entropies = np.sort(entropies)
    n = len(entropies)
    start = int(n * 0.5 * (1 - percentile))
    end = int(n - n * 0.5 * (1 - percentile))
    pooled = entropies[start:end] if end > start else entropies

    return float(np.mean(pooled))


# ═══════════════════════════════════════════════════════════════════════════════
#  GM-LOG (Xue et al. 2014)
# ═══════════════════════════════════════════════════════════════════════════════

def _gmlog_jan(gray, sigma=0.5, epsilon=0.25):
    """JAN-normalized Gradient-Magnitude and Laplacian-of-Gaussian channels
    (shared by the gmlog metrics). Returns ``(gm_n, log_n)`` float64 arrays."""
    gray_f = gray.astype(np.float64)

    ksize = int(2 * np.ceil(3 * sigma) + 1 + 2)
    if ksize % 2 == 0:
        ksize += 1

    # cv2.Sobel only supports ksize ∈ {1, 3, 5, 7}
    sobel_ksize = min(ksize, 7)

    grad_x = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=sobel_ksize)
    grad_y = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=sobel_ksize)
    gm = cv2.magnitude(grad_x, grad_y)

    blurred = cv2.GaussianBlur(gray_f, (ksize, ksize), sigma)
    log = np.abs(cv2.Laplacian(blurred, cv2.CV_64F, ksize=ksize))

    sigma_jan = 2 * sigma
    ksize_jan = int(2 * np.ceil(3 * sigma_jan) + 1)
    if ksize_jan % 2 == 0:
        ksize_jan += 1
    f = np.sqrt(gm ** 2 + log ** 2)
    n = np.sqrt(cv2.GaussianBlur(f ** 2, (ksize_jan, ksize_jan), sigma_jan))
    gm_n = gm / (n + epsilon)
    log_n = log / (n + epsilon)

    return gm_n, log_n


def gmlog_features(gray, sigma=0.5, epsilon=0.25,
                   bins_gm=10, bins_log=10, alpha=1e-4):
    """GM-LOG 40-dim feature vector (Xue et al. 2014): from the JAN-normalized
    GM/LoG joint histogram, the marginals (n_g, n_l) and independency
    distributions (q_g, q_l). Returns a dict ``gmlog_{ng,nl,qg,ql}_0..9``.
    ``gray`` is uint8 grayscale."""
    gm_n, log_n = _gmlog_jan(gray, sigma, epsilon)

    # Joint 2-D histogram (Eq. 12)
    k, _, _ = np.histogram2d(
        gm_n.flatten(), log_n.flatten(),
        bins=[bins_gm, bins_log],
    )
    k_sum = k.sum()
    if k_sum > 0:
        k /= k_sum

    # Marginal distributions (Eq. 13)
    n_g = np.sum(k, axis=1)  # (bins_gm,)
    n_l = np.sum(k, axis=0)  # (bins_log,)

    # Independency distributions (Eqs. 14–15)
    # Note: the ignaciohrdz implementation has a broadcasting bug in q_l —
    # it does k/(n_g+α) which broadcasts as k[i,j] / n_g[j] instead of the
    # paper-correct k[i,j] / n_g[i].  We fix this with n_g[:, np.newaxis].
    q_g = (k / (n_l + alpha)).mean(axis=1)  # (bins_gm,)
    q_l = (k / (n_g[:, np.newaxis] + alpha)).mean(axis=0)  # (bins_log,)

    result = {}
    for i, v in enumerate(n_g):
        result[f'gmlog_ng_{i}'] = float(v)
    for i, v in enumerate(n_l):
        result[f'gmlog_nl_{i}'] = float(v)
    for i, v in enumerate(q_g):
        result[f'gmlog_qg_{i}'] = float(v)
    for i, v in enumerate(q_l):
        result[f'gmlog_ql_{i}'] = float(v)

    return result


def gmlog_energy(gray, sigma=0.5, epsilon=0.25):
    """GM-LOG scalar energy: ``mean(sqrt(GM_n^2 + LoG_n^2))`` — a scalar
    gradient-structure proxy (not the paper's feature set). ``gray`` is uint8."""
    gm_n, log_n = _gmlog_jan(gray, sigma, epsilon)
    return float(np.mean(np.sqrt(gm_n ** 2 + log_n ** 2)))

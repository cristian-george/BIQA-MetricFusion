"""
Original hand-crafted image quality metrics.

All functions in this module depend only on **numpy**, **OpenCV** and
**PyWavelets** — no optional or GPU dependencies.

Metrics
-------
- **contrast** — Local RMS Contrast (Peli 1990)
- **noise**    — Multi-scale Wavelet MAD (Donoho & Johnstone 1994)
- **sharpness** — Tenengrad gradient energy (Krotkov 1988)
- **colorfulness** — Lab-based chroma magnitude (adapted from Hasler 2003)
"""

import cv2
import numpy as np
import pywt


# ═══════════════════════════════════════════════════════════════════════════════
#  Colour-space helpers
# ═══════════════════════════════════════════════════════════════════════════════

def srgb_to_linear(img):
    """Convert sRGB image (0–255 uint8) to linear RGB (0–1 float32).

    Applies the inverse sRGB transfer function (IEC 61966-2-1).
    """
    img = img.astype(np.float32) / 255.0
    mask = img <= 0.04045
    out = np.empty_like(img)
    out[mask] = img[mask] / 12.92
    out[~mask] = ((img[~mask] + 0.055) / 1.055) ** 2.4
    return out


def luminance_from_rgb(rgb):
    """Compute luminance (Y) from linear RGB using ITU-R BT.709 coefficients."""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


# ═══════════════════════════════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def contrast_rms(Y, block=32):
    """Local RMS contrast: mean of per-block sigma/mu over ``block``-sized blocks;
    higher -> more contrast. ``Y`` is a 2-D linear-luminance array."""
    h, w = Y.shape
    contrasts = []

    for y in range(0, h, block):
        for x in range(0, w, block):
            patch = Y[y:y + block, x:x + block]
            if patch.size < block * block // 2:
                continue
            m = np.mean(patch)
            if m > 1e-6:
                contrasts.append(np.std(patch) / m)

    return float(np.mean(contrasts)) if contrasts else 0.0


def noise_wavelet_mad(Y, levels=2):
    """Noise sigma via Haar-wavelet MAD of the high-frequency coefficients
    (Donoho & Johnstone 1994). ``Y`` is a 2-D linear-luminance array."""
    coeffs = pywt.wavedec2(Y, "haar", level=levels)
    hf = []
    for level in coeffs[1:]:
        for band in level:
            hf.append(band.ravel())
    hf = np.concatenate(hf)
    return float(np.median(np.abs(hf))) / 0.6745


def sharpness_tenengrad(Y):
    """Tenengrad sharpness: mean squared Sobel gradient magnitude (Krotkov 1988);
    higher -> sharper. ``Y`` is a 2-D linear-luminance array."""
    Y_scaled = (Y * 255).astype(np.float64)
    Gx = cv2.Sobel(Y_scaled, cv2.CV_64F, 1, 0, ksize=3)
    Gy = cv2.Sobel(Y_scaled, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(Gx ** 2 + Gy ** 2))


def colorfulness_lab(srgb):
    """Colorfulness: mean CIELab chroma sqrt(a^2 + b^2) (adapted from Hasler &
    Süsstrunk 2003); higher -> more colorful.

    ``srgb`` must be gamma-encoded sRGB in [0, 1] float: OpenCV's RGB2Lab assumes
    sRGB and linearizes internally, so passing linear RGB double-degammas it.
    """
    rgb_f32 = np.clip(srgb, 0, 1).astype(np.float32)
    lab = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2Lab)
    a = lab[..., 1]
    b = lab[..., 2]
    return float(np.mean(np.sqrt(a ** 2 + b ** 2)))

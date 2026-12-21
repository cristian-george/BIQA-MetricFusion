"""
Unified compute / normalize / precompute API for the NR-IQA metrics.

- ``compute_metrics`` — raw metric values for one image
- ``normalize_metrics`` — map raw values to (0, 1), higher = better
- ``precompute_for_dataset`` — batch-compute a whole dataset to CSV
"""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from util.metrics.original import srgb_to_linear, luminance_from_rgb
from util.metrics.classical_nr import gmlog_features
from util.metrics.pyiqa_nr import compute_pyiqa_metric
from util.metrics.registry import (
    METRIC_REGISTRY,
    UNIT_TRANSFORM,
    ORIGINAL_METRICS,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Single-image computation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(image_path, metrics=None):
    """Compute the given ``metrics`` for one image; returns ``{name: float}``.
    ``metrics`` defaults to ``ORIGINAL_METRICS``."""
    if metrics is None:
        metrics = ORIGINAL_METRICS

    needs = {METRIC_REGISTRY[m][1] for m in metrics if m in METRIC_REGISTRY}

    img = gray = Y = srgb = None

    if needs & {'Y', 'rgb', 'gray', 'gray_multi'}:
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")

    if needs & {'gray', 'gray_multi'}:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if 'Y' in needs or 'rgb' in needs:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if 'Y' in needs:
        Y = luminance_from_rgb(srgb_to_linear(rgb))
    if 'rgb' in needs:
        # sRGB in [0, 1] — COLOR_RGB2Lab (used by colorfulness) expects
        # gamma-encoded sRGB, not linear RGB.
        srgb = rgb.astype(np.float32) / 255.0

    # Pre-compute GM-LOG histogram features once if any are requested
    gmlog_cache = None
    if 'gray_multi' in needs:
        gmlog_cache = gmlog_features(gray)

    results = {}
    for m in metrics:
        if m not in METRIC_REGISTRY:
            raise ValueError(
                f"Unknown metric '{m}'. "
                f"Available: {list(METRIC_REGISTRY.keys())}"
            )
        func, kind = METRIC_REGISTRY[m]
        if kind == 'Y':
            val = func(Y)
        elif kind == 'rgb':
            val = func(srgb)
        elif kind == 'gray':
            val = func(gray)
        elif kind == 'gray_multi':
            val = gmlog_cache[m]
        elif kind == 'path':
            val = func(image_path)
        else:
            val = 0.0

        results[m] = val

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Normalisation
# ═══════════════════════════════════════════════════════════════════════════════

def normalize_metrics(raw):
    """Map raw metrics to ``(0, 1)``, higher = better, via the pointwise
    ``x/(1+x)`` or ``1/(1+x)`` transform (no dataset statistics).

    Returns ``{name + '_norm': float}`` for metrics with a defined polarity;
    GM-LOG histogram bins (polarity 0) are excluded.
    """
    out = {}
    for name, val in raw.items():
        if name in UNIT_TRANSFORM:
            out[f'{name}_norm'] = UNIT_TRANSFORM[name](val)
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Dataset precomputation  (with parallel CPU metrics)
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_cpu_metrics_for_image(image_path, cpu_metrics):
    """Worker function for parallel CPU metric computation.

    Designed to run in a ``ProcessPoolExecutor`` worker — all state is
    local, and no GPU / torch resources are touched.

    Args:
        image_path: Absolute path to the image.
        cpu_metrics: List of metric names that use CPU only (Y/rgb/gray).

    Returns:
        ``{metric_name: float, metric_name_norm: float, ...}`` or
        ``{metric_name: nan, ...}`` on error.
    """
    try:
        raw = compute_metrics(image_path, metrics=cpu_metrics)
        raw.update(normalize_metrics(raw))
        return raw
    except Exception as e:
        print(f"  Error: {image_path}: {e}")
        return {m: np.nan for m in cpu_metrics}


def precompute_for_dataset(image_dir, labels_csv, output_csv,
                           metrics=None, num_workers=1):
    """Compute ``metrics`` for every image in ``labels_csv`` and merge into a CSV.

    Each scalar metric gets a raw ``<name>`` column and a ``<name>_norm`` column
    (mapped to (0, 1), higher = better). CPU metrics run in parallel across
    ``num_workers``; pyiqa (GPU) metrics run sequentially. Returns ``output_csv``.
    """
    if metrics is None:
        metrics = ORIGINAL_METRICS

    cpu_metrics = [m for m in metrics if METRIC_REGISTRY[m][1] != 'path']
    gpu_metrics = [m for m in metrics if METRIC_REGISTRY[m][1] == 'path']

    labels_df = pd.read_csv(labels_csv)
    image_names = labels_df['image_name'].tolist()
    image_paths = [os.path.join(image_dir, name) for name in image_names]

    print(f"\nPrecomputing metrics for: {image_dir}")
    print(f"  CPU metrics ({len(cpu_metrics)}): {cpu_metrics}")
    if gpu_metrics:
        print(f"  GPU/pyiqa metrics ({len(gpu_metrics)}): {gpu_metrics}")
    print(f"  Workers: {num_workers}")

    # ── Phase 1: CPU metrics (parallelized) ──────────────────────────────

    cpu_results = {}

    if cpu_metrics:
        if num_workers > 1:
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(
                        _compute_cpu_metrics_for_image, path, cpu_metrics,
                    ): name
                    for path, name in zip(image_paths, image_names)
                }
                for future in tqdm(
                        as_completed(futures),
                        total=len(futures),
                        desc="CPU metrics (parallel)",
                ):
                    name = futures[future]
                    cpu_results[name] = future.result()
        else:
            for path, name in tqdm(
                    zip(image_paths, image_names),
                    total=len(image_names),
                    desc="CPU metrics",
            ):
                cpu_results[name] = _compute_cpu_metrics_for_image(
                    path, cpu_metrics,
                )

    # ── Phase 2: GPU / pyiqa metrics (sequential) ─────────────────────────

    gpu_results = {}

    if gpu_metrics:
        for path, name in tqdm(
                zip(image_paths, image_names),
                total=len(image_names),
                desc="pyiqa metrics",
        ):
            row = {}
            for m in gpu_metrics:
                try:
                    val = compute_pyiqa_metric(path, m)
                    row[m] = val
                    if m in UNIT_TRANSFORM:
                        row[f'{m}_norm'] = UNIT_TRANSFORM[m](val)
                except Exception as e:
                    print(f"  Error ({m}): {path}: {e}")
                    row[m] = np.nan
            gpu_results[name] = row

    # ── Merge results ─────────────────────────────────────────────────────

    rows = []
    for name in image_names:
        row_data = {'image_name': name}
        if name in cpu_results:
            row_data.update(cpu_results[name])
        if name in gpu_results:
            row_data.update(gpu_results[name])
        rows.append(row_data)

    metrics_df = pd.DataFrame(rows)

    # ── Replace NaNs (from failed computations) with the column median ────
    metric_cols = [c for c in metrics_df.columns if c != 'image_name']
    for col in metric_cols:
        n_nan = int(metrics_df[col].isna().sum())
        if n_nan == 0:
            continue
        median = metrics_df[col].median()
        if pd.isna(median):
            print(f"  Warning: column '{col}' is entirely NaN — "
                  f"cannot fill with median, leaving as NaN.")
            continue
        metrics_df[col] = metrics_df[col].fillna(median)
        print(f"  Filled {n_nan} NaN(s) in '{col}' with median {median:.4f}")

    # Build the ordered column list: raw columns, then norm columns
    norm_cols = [f'{m}_norm' for m in metrics if m in UNIT_TRANSFORM]
    all_cols = list(metrics) + norm_cols

    print("\n--- Statistics ---")
    for col in all_cols:
        if col not in metrics_df.columns:
            continue
        vals = metrics_df[col].dropna()
        if len(vals) > 0:
            print(
                f"  {col}: min={vals.min():.4f}, max={vals.max():.4f}, "
                f"median={vals.median():.4f}, mean={vals.mean():.4f}"
            )

    merged_df = labels_df.merge(metrics_df, on='image_name', how='left')
    os.makedirs(os.path.dirname(output_csv) or '.', exist_ok=True)
    merged_df.to_csv(output_csv, index=False)
    print(f"\nSaved to: {output_csv}")

    return output_csv

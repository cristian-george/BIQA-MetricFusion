"""
Precompute NR-IQA metrics for a dataset's train/val splits and save as CSV.

Run from the project root, e.g.:
    python util/precompute_classical_metrics.py --metrics selected --num-workers 8

``--metrics`` picks a group (see ``METRIC_GROUPS``); ``--dataset-root`` sets the
dataset directory.
"""

import os
import sys
import argparse

# Put the project root (parent of util/) on sys.path so this can be run as
# `python util/precompute_classical_metrics.py` from the project root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from util.metrics import (
    precompute_for_dataset,
    ORIGINAL_METRICS,
    CLASSICAL_NR_METRICS,
    CLASSICAL_NR_METRICS_COMPACT,
    ALL_CLASSICAL_METRICS,
    PYIQA_NR_METRICS,
    ALL_METRICS,
    GMLOG_FEATURES,
)

DATASET_ROOT = "../../Datasets/KonIQ-10K/"

# Curated, non-redundant set — one metric per orthogonal quality axis,
# with leakage-free pyiqa priors (clipiqa = zero-shot, niqe = opinion-unaware).
SELECTED_METRICS = [
    'blur_effect',    # sharpness/blur — perceptual, bounded (Crete 2007)
    'noise',          # noise — wavelet MAD (the only noise axis)
    'contrast',       # tonal contrast — block RMS σ/μ (cleaner than nanda_cutler)
    'colorfulness',   # color — CIELab chroma magnitude
    'gmlog_energy',   # gradient structure — JAN-normalized (contrast-invariant)
    'clipiqa',        # pyiqa: zero-shot CLIP prior (not trained on KonIQ)
    'niqe',           # pyiqa: opinion-unaware naturalness (no MOS training)
]

METRIC_GROUPS = {
    'original': ORIGINAL_METRICS,
    'classical': CLASSICAL_NR_METRICS,
    'classical_compact': CLASSICAL_NR_METRICS_COMPACT,
    'gmlog': GMLOG_FEATURES,
    'all_classical': ALL_CLASSICAL_METRICS,
    'all_classical_compact': ORIGINAL_METRICS + CLASSICAL_NR_METRICS_COMPACT,
    'pyiqa': PYIQA_NR_METRICS,
    'all_compact': ORIGINAL_METRICS + CLASSICAL_NR_METRICS_COMPACT + PYIQA_NR_METRICS,
    'all': ALL_METRICS,
    'selected': SELECTED_METRICS,
}
"""Available metric groups for the ``--metrics`` flag."""

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Precompute IQA metrics for a dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--metrics', type=str, default='selected',
        choices=list(METRIC_GROUPS.keys()),
        help=(
            "Which group of metrics to compute: "
            "'original' (4 original), "
            "'classical' (7 scalar + 40 gmlog histogram = 47), "
            "'classical_compact' (8 scalar, gmlog as single energy), "
            "'gmlog' (40 GM-LOG histogram features only), "
            "'all_classical' (original + classical), "
            "'all_classical_compact' (original + classical_compact), "
            "'pyiqa' (9 deep-learning NR-IQA via pyiqa), "
            "'all_compact' (original + classical_compact + pyiqa), "
            "'all' (everything), "
            "'selected' (7 curated, non-redundant: blur_effect, noise, "
            "contrast, colorfulness, gmlog_energy, clipiqa, niqe). "
            "Default: selected"
        ),
    )
    parser.add_argument(
        '--dataset-root', type=str, default=DATASET_ROOT,
        help="Root directory of the dataset (default: %(default)s).",
    )
    parser.add_argument(
        '--num-workers', type=int, default=4,
        help=(
            "Number of parallel workers for CPU-bound metrics. "
            "Set to the number of CPU cores for maximum throughput. "
            "pyiqa (GPU) metrics are always sequential. Default: 4"
        ),
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root
    metrics = METRIC_GROUPS[args.metrics]
    dataset_name = os.path.basename(dataset_root.rstrip('/'))

    train_image_dir = os.path.join(dataset_root, "train")
    train_labels_csv = os.path.join(dataset_root, "train_labels.csv")
    train_output_csv = os.path.join(
        dataset_root, f"{dataset_name}_train_classical_metrics.csv"
    )

    val_image_dir = os.path.join(dataset_root, "val")
    val_labels_csv = os.path.join(dataset_root, "val_labels.csv")
    val_output_csv = os.path.join(
        dataset_root, f"{dataset_name}_val_classical_metrics.csv"
    )

    print(f"\nMetric group: {args.metrics} ({len(metrics)} metrics)")
    print(f"Metrics: {metrics}")
    print(f"Dataset root: {dataset_root}")
    print(f"Workers: {args.num_workers}")

    precompute_for_dataset(
        image_dir=train_image_dir,
        labels_csv=train_labels_csv,
        output_csv=train_output_csv,
        metrics=metrics,
        num_workers=args.num_workers,
    )

    precompute_for_dataset(
        image_dir=val_image_dir,
        labels_csv=val_labels_csv,
        output_csv=val_output_csv,
        metrics=metrics,
        num_workers=args.num_workers,
    )

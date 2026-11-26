"""SAR single-source baseline for APMCM 2026 Problem A, Problem 1.

CPU-only pipeline: read the inner zips directly (optional per-file disk cache),
spatial-block train/val/test split, threshold (val-tuned) or pixel-classifier
baselines, and the full set of metrics required by the problem statement.
"""

__version__ = "1.0.0"

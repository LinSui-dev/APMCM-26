"""Configuration loading (YAML merged over code defaults) and validation.

All defaults live here; the YAML files in configs/ only override what the
user cares about (data paths, split sizes, model knobs).
"""
from __future__ import annotations

import copy
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

DEFAULTS: dict = {
    "data": {
        # Windows work-computer defaults (forward slashes are fine on Windows).
        "sar_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 1/Problem A Dataset 1/Dataset/post-disaster SAR images.zip",
        "label_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 1/Problem A Dataset 1/Dataset/label information.zip",
        # File stems WITHOUT extension; {id} is replaced by the 4-digit id.
        # The code matches files case-insensitively and adds the .tif suffix.
        "sar_template": "after_gf3_hh_{id}",
        "label_template": "label_{id}",
        "id_min": 1001,
        "id_max": 2000,
        # Optional: restrict to an explicit id list (comma list on the CLI).
        "sample_ids": None,
        # Optional: cap the number of ids (sorted) — for smoke runs.
        "max_samples": None,
        # Optional per-file disk cache (files are copied out of the zip on
        # first access; the zip itself is never extracted). None = no cache.
        "cache_dir": "D:/Grok_working_space/apmcm-26/p1-sar-cache",
        # Georeferencing backend: auto = rasterio if importable, else Pillow tags.
        "backend": "auto",
        # Confirmed anomaly patches (kept in the pipeline, flagged only; not dropped from train).
        "known_anomaly_ids": [1001, 1375],
        "known_anomaly_note": "patches where pre-existing water is also labeled 1 "
                             "(1001, 1375); recorded separately, kept in the pipeline, "
                             "main convention unchanged, not dropped from train",
        # Sampled but not yet confirmed; audit only, not treated as confirmed anomalies.
        "pending_review_ids": [1700],
        "pending_review_note": "sampled patches still under review (1700 is almost "
                               "entirely labeled 1); recorded in the audit only, "
                               "not treated as confirmed anomalies, not dropped from train",
    },
    "georef": {
        # Last-resort constants used ONLY when a file has no usable geotags
        # (expected never). Recorded per file in patch_meta.csv / run_info.
        "fallback_pixel_deg": 8.333e-5,
        "fallback_lat_deg": 28.8,
        # If the label file lacks georeferencing: use the SAR georef of the
        # same id ("use_sar") or the fallback constants ("independent").
        "label_georef_fallback": "use_sar",
    },
    "split": {
        # Main split = spatial blocking. 'kmeans' clusters patch centers by
        # lat/lon; 'grid' uses a lon/lat grid; 'random' is the optimistic
        # upper-bound comparison (not the main result).
        "method": "kmeans",
        "n_clusters": 24,
        "grid_cells": [6, 6],
        "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "seed": 42,
        # Also write a random split CSV for the upper-bound comparison.
        "also_random_split": True,
        # Which split the pipeline actually uses: 'spatial' | 'random'.
        "use": "spatial",
    },
    "model": {
        "name": "threshold",  # threshold | pixel_lr | pixel_rf
        "threshold": {
            # val_tuned: grid of candidates selected on the VAL set by IoU/area.
            # global_quantile / otsu: fixed, no tuning.
            "mode": "val_tuned",
            "global_quantile": 0.30,
            "grid_quantiles": {"start": 0.10, "end": 0.60, "step": 0.02},
            "per_image_quantiles": [0.25, 0.30, 0.35, 0.40, 0.45],
            "select_on": "iou",  # iou | iou_macro | area_mae
        },
        "morphology": {
            # auto = search {none, close_open, open_close} on val; else fixed.
            "mode": "auto",
            "kernel": 3,
        },
        "pixel_classifier": {
            "window_scales": [3, 5],
            "max_train_pixels": 200000,
            "morph": "none",  # none | close_open | open_close (post-processing)
            "morph_kernel": 3,
            "lr": {"C": 1.0, "max_iter": 1000, "class_weight": "balanced"},
            "rf": {"n_estimators": 80, "max_depth": 14, "n_jobs": -1, "class_weight": "balanced"},
        },
    },
    "evaluate": {
        "splits": ["test"],  # test is evaluated once, at the end
        "boundary_metrics": True,
        # Stratification bins of the true flooded-fraction (% of labeled-1
        # pixels), as (lo, hi] percent, first bin = empty patches.
        "strata_pct": [[0, 0], [0, 1], [1, 5], [5, 20], [20, 101]],
    },
    "outputs": {"dir": "outputs"},
    "smoke": False,  # true -> results land in outputs/smoke/ and are marked NOT official
}


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict:
    if yaml is None:
        raise ImportError(
            "PyYAML is required to read the config. Install with: pip install -r requirements.txt"
        )
    with open(path, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    cfg = deep_merge(DEFAULTS, user)
    _validate(cfg, path)
    return cfg


def _validate(cfg: dict, path) -> None:
    ratios = cfg["split"]["ratios"]
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"{path}: split.ratios must sum to 1, got {ratios}")
    if cfg["split"]["use"] not in ("spatial", "random"):
        raise ValueError(f"{path}: split.use must be 'spatial' or 'random'")
    if cfg["split"]["method"] not in ("kmeans", "grid", "random"):
        raise ValueError(f"{path}: split.method must be kmeans|grid|random")
    if cfg["model"]["name"] not in ("threshold", "pixel_lr", "pixel_rf"):
        raise ValueError(f"{path}: model.name must be threshold|pixel_lr|pixel_rf")
    t = cfg["model"]["threshold"]
    if t["mode"] not in ("val_tuned", "global_quantile", "otsu"):
        raise ValueError(f"{path}: model.threshold.mode must be val_tuned|global_quantile|otsu")
    if t["select_on"] not in ("iou", "iou_macro", "area_mae"):
        raise ValueError(f"{path}: model.threshold.select_on must be iou|iou_macro|area_mae")
    if cfg["data"]["backend"] not in ("auto", "rasterio", "pil"):
        raise ValueError(f"{path}: data.backend must be auto|rasterio|pil")
    if cfg["georef"]["label_georef_fallback"] not in ("use_sar", "independent"):
        raise ValueError(f"{path}: georef.label_georef_fallback must be use_sar|independent")
    if cfg["data"].get("sample_ids") is not None:
        cfg["data"]["sample_ids"] = [int(x) for x in cfg["data"]["sample_ids"]]

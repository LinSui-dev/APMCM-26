"""Configuration loading (YAML merged over code defaults) and validation.

All defaults live here; the YAML files in configs/ only override what the
user cares about (data paths, split CSV path, training knobs). The same
merge/validate structure as the SAR baseline (sar_baseline/config.py).

The dataset split is ALWAYS loaded from an existing CSV (default: the SAR
baseline's spatial_split.csv, 684 train / 160 val / 156 test). This pipeline
never re-creates a split; see split_io.validate_split for the hard count check.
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
        # The code reads the INNER zips directly - the official root archives
        # are never extracted. A plain extracted directory works too.
        "optical_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 2/Problem A Dataset 2/Dataset/pre-disaster optical images.zip",
        "sar_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 1/Problem A Dataset 1/Dataset/post-disaster SAR images.zip",
        "label_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 1/Problem A Dataset 1/Dataset/label information.zip",
        # File stems WITHOUT extension; {id} is replaced by the 4-digit id.
        # The code matches file names case-insensitively and adds the .tif suffix.
        "optical_template": "before_s2_{id}",
        "sar_template": "after_gf3_hh_{id}",
        "label_template": "label_{id}",
        "id_min": 1001,
        "id_max": 2000,
        # Optional: restrict to an explicit id list (comma list on the CLI).
        "sample_ids": None,
        # Optional: cap the number of ids (sorted) - for smoke runs.
        "max_samples": None,
        # Optional per-file disk cache (files are copied out of the zip on
        # first access; the zip itself is never extracted). None = no cache.
        "cache_dir": "D:/Grok_working_space/apmcm-26/p1-unet-cache",
        # Georeferencing backend: auto = rasterio if importable, else Pillow tags.
        "backend": "auto",
        # Decoded pixel arrays are kept in RAM after first read (fast epochs).
        # ~400 MB for all 1000 patches; set false if RAM is tight.
        "ram_cache": True,
        # Anomaly patches: recorded/flagged only - labels are NEVER changed and
        # the patches are NEVER removed from any set (1001/1375 = audit list;
        # 1700 = to verify). 1001 is in TEST, 1375 and 1700 in VAL per the
        # official spatial_split.csv; the code re-reads the CSV at startup and
        # warns if an anomaly is found in a different split.
        "known_anomaly_ids": [1001, 1375, 1700],
        "anomaly_notes": {
            1001: "audit: river-channel pre-existing dark water partly labeled 1 (mixed)",
            1375: "audit: pre-existing lake almost fully labeled 1 (behaves like all post-flood water)",
            1700: "to verify (待核): ~98% of pixels labeled 1, interpretation unclear",
        },
        "anomaly_expected_split": {1001: "test", 1375: "val", 1700: "val"},
    },
    "georef": {
        # Last-resort constants used ONLY when a file has no usable geotags
        # (expected never). Recorded per file in run_info.
        "fallback_pixel_deg": 8.333e-5,
        "fallback_lat_deg": 28.8,
        # If the label file lacks georeferencing: use the SAR georef of the
        # same id ("use_sar") or the fallback constants ("independent").
        "label_georef_fallback": "use_sar",
    },
    "split": {
        # The EXISTING spatial split (684 train / 160 val / 156 test) is loaded
        # from this CSV - it is never re-created. Use --split-csv to override.
        "split_csv": "D:/Grok_working_space/apmcm-26/p1-sar-baseline/outputs/run_20261126_180431/split/spatial_split.csv",
        # Hard check: the CSV must contain exactly these counts, otherwise the
        # pipeline refuses to start (no silent re-splitting).
        "expected_counts": {"train": 684, "val": 160, "test": 156},
        # ONLY for smoke runs on a subset of patches: allow counts != 684/160/156
        # and ids missing from the CSV (results stay marked NOT OFFICIAL).
        "allow_subset": False,
    },
    "model": {
        "name": "concat",  # concat | dual (see models.py)
        "base_channels": 16,
        "levels": 4,  # encoder depth: 16 -> 32 -> 64 -> 128 with base_channels=16
        "in_optical_channels": 4,  # RGBA: the 4th channel is an UNKNOWN auxiliary band
        "in_sar_channels": 1,
        # Input normalization: uint8 pixel values are divided by this.
        "input_norm": 255.0,
    },
    "train": {
        "epochs": 60,
        "batch_size": 8,
        "lr": 0.001,
        "weight_decay": 0.0001,
        "loss": "bce_dice",  # bce_dice | bce | dice
        "dice_eps": 1.0,
        "augment": True,  # h/v flip + rot90, SAME transform for all inputs and the label
        "seed": 42,
        "early_stop_patience": 10,  # patience on VAL pooled IoU @ 0.5
        # Threshold selection on the VAL set: iou = pooled IoU (main),
        # iou_macro = pooled F1, area_mae = val MAE. Never accuracy.
        "select_on": "iou",
        "threshold_grid": {"start": 0.05, "end": 0.95, "step": 0.05},
        "device": "auto",  # auto | cpu | cuda
        "num_workers": 0,
    },
    "evaluate": {
        # val = reference, test = the OFFICIAL number (evaluated once, at the end).
        "splits": ["val", "test"],
        "save_pred_masks": False,  # optional .npy per patch under eval/<split>/pred_masks/
        "boundary_metrics": True,
        # Stratification bins of the true flooded-fraction (% of labeled-1
        # pixels), as (lo, hi] percent, first bin = empty patches.
        "strata_pct": [[0, 0], [0, 1], [1, 5], [5, 20], [20, 101]],
    },
    "compare": {
        # Summary CSV of the SAR threshold baseline (read-only). If the file is
        # not readable the column is left blank and a note is written - never
        # filled from memory.
        "baseline_summary_csv": "D:/Grok_working_space/apmcm-26/p1-sar-baseline/outputs/run_20261126_180431/eval/test/summary_metrics.csv",
        "baseline_label": "SAR threshold baseline (run_20261126_180431)",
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
    if cfg["model"]["name"] not in ("concat", "dual"):
        raise ValueError(f"{path}: model.name must be concat|dual")
    n_opt = int(cfg["model"]["in_optical_channels"])
    n_sar = int(cfg["model"]["in_sar_channels"])
    if n_opt < 0 or n_sar < 0 or n_opt > 4 or n_sar > 1 or (n_opt + n_sar) <= 0:
        raise ValueError(
            f"{path}: in_optical_channels must be 0-4 and in_sar_channels 0-1, with at least one channel"
        )
    if cfg["model"]["name"] == "dual" and (n_opt == 0 or n_sar == 0):
        raise ValueError(f"{path}: dual-branch models need both optical and SAR channels; use concat for ablations")
    t = cfg["train"]
    if t["loss"] not in ("bce_dice", "bce", "dice"):
        raise ValueError(f"{path}: train.loss must be bce_dice|bce|dice")
    if t["select_on"] not in ("iou", "iou_macro", "area_mae"):
        raise ValueError(f"{path}: train.select_on must be iou|iou_macro|area_mae")
    if t["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError(f"{path}: train.device must be auto|cpu|cuda")
    if t["early_stop_patience"] <= 0 or t["epochs"] <= 0:
        raise ValueError(f"{path}: train.epochs and early_stop_patience must be > 0")
    g = t["threshold_grid"]
    if not (0 < g["start"] < g["end"] <= 1.0 and g["step"] > 0):
        raise ValueError(f"{path}: train.threshold_grid needs 0 < start < end <= 1 and step > 0")
    if cfg["data"]["backend"] not in ("auto", "rasterio", "pil"):
        raise ValueError(f"{path}: data.backend must be auto|rasterio|pil")
    if cfg["georef"]["label_georef_fallback"] not in ("use_sar", "independent"):
        raise ValueError(f"{path}: georef.label_georef_fallback must be use_sar|independent")
    if cfg["data"].get("sample_ids") is not None:
        cfg["data"]["sample_ids"] = [int(x) for x in cfg["data"]["sample_ids"]]
    if cfg["data"].get("max_samples") is not None:
        cfg["data"]["max_samples"] = int(cfg["data"]["max_samples"])
    ec = cfg["split"]["expected_counts"]
    if not (set(ec.keys()) == {"train", "val", "test"} and all(v >= 0 for v in ec.values())):
        raise ValueError(f"{path}: split.expected_counts must map train/val/test to ints")
    aes = cfg["data"].get("anomaly_expected_split", {})
    for k, v in aes.items():
        if v not in ("train", "val", "test"):
            raise ValueError(f"{path}: data.anomaly_expected_split values must be train|val|test")

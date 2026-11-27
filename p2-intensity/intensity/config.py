"""Configuration loading (YAML merged over code defaults).

Same merge structure as p1-unet-fusion/unet_fusion/config.py. The existing
pipeline modules are imported READ-ONLY via sys.path (common.py) and are never
modified.

Invariants encoded here:
  * split CSV: loaded from an EXISTING file, hard-checked 684/160/156 in full
    mode - never re-created;
  * thresholds: calibrated on train+val truth ONLY (never the test set);
  * missing prediction masks in full mode -> hard error (never invented);
  * degenerate calibration -> documented fallback placeholder constants and
    the run is marked NOT OFFICIAL.
"""
from __future__ import annotations

import copy
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

DEFAULTS: dict = {
    "smoke": False,
    "unet_fusion_root": None,  # None -> resolved relative to this delivery dir
    "data": {
        "optical_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 2/Problem A Dataset 2/Dataset/pre-disaster optical images.zip",
        "sar_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 1/Problem A Dataset 1/Dataset/post-disaster SAR images.zip",
        "label_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 1/Problem A Dataset 1/Dataset/label information.zip",
        "optical_template": "before_s2_{id}",
        "sar_template": "after_gf3_hh_{id}",
        "label_template": "label_{id}",
        "backend": "auto",
        "cache_dir": None,
        "ram_cache": False,
        "known_anomaly_ids": [1001, 1225, 1375, 1700],
        "anomaly_notes": {
            1001: "audit: river-channel pre-existing dark water partly labeled 1 (mixed)",
            1225: "audit: recorded; NOT a high-confidence 'pre-existing water labeled 1' example",
            1375: "audit: pre-existing lake almost fully labeled 1 (behaves like all post-flood water)",
            1700: "to verify (待核): ~98% of pixels labeled 1, interpretation unclear",
        },
        "anomaly_expected_split": {1001: "test", 1375: "val", 1700: "val"},
    },
    "georef": {
        "fallback_pixel_deg": 8.333e-5,
        "fallback_lat_deg": 28.8,
        "label_georef_fallback": "use_sar",
    },
    "split": {
        "split_csv": "D:/Grok_working_space/apmcm-26/p1-sar-baseline/outputs/run_20261126_180431/split/spatial_split.csv",
        "expected_counts": {"train": 684, "val": 160, "test": 156},
        "allow_subset": False,
    },
    "pred_masks": {
        "source": "model",  # model | synthetic (smoke only)
        "dir_template": "D:/Grok_working_space/apmcm-26/p1-unet-fusion/outputs/concat_pred_masks/from_20261126_235633/{split}",
        "synthetic": {"seed": 20261127, "flip_p": 0.03},
    },
    "intensity": {
        # rule: quantile (default) | custom | two_dimensional
        "rule": "quantile",
        # quantile rule: tau = quantiles of train+val truth p (percent).
        # 50/75/90: "general" = below the calibration median; top 10% =
        # extremely strong. Method 'linear' of np.quantile (fixed).
        "quantile_rule": {"q": [0.50, 0.75, 0.90], "method": "linear"},
        # rule=custom: user-specified tau (percent). Operational definition,
        # NOT an official standard.
        "custom_thresholds_pct": [5.0, 15.0, 30.0],
        # 2-D rule: p primary + A_new lower bound per upper level, to avoid
        # "tiny area but p=100% -> extremely strong". The 0.1/0.5/1.0 km2 are
        # PLACEHOLDER constants (configurable), NOT official thresholds; in a
        # formal run they must be set from the train/val truth A_new
        # distribution or explicitly declared as an assumption.
        "two_dim_a_lower_km2": [0.1, 0.5, 1.0],
        # Robustness: with fewer calibration patches than this, or quantiles
        # that do not satisfy 0 < tau1 < tau2 < tau3, the calibration is
        # DEGENERATE and (if enabled) the fallback placeholder constants are
        # used with the run marked NOT OFFICIAL.
        "min_calibration_samples": 10,
        "fallback_if_degenerate": True,
        "fallback_thresholds_pct": [5.0, 15.0, 30.0],
        # A unit whose predicted p is within +/- this many percentage points
        # of the nearest threshold is flagged "critical".
        "critical_window_pp": 5.0,
    },
    "sensitivity": {
        # perturb the PREDICTED p by these percentage points (clamped to
        # [0, 100]) and regrade.
        "p_shifts_pp": [-10.0, -5.0, 5.0, 10.0],
        # scale the PREDICTED A_new by these factors and regrade (p recomputed
        # from the scaled A_new over the unchanged A_study).
        "area_scales": [0.8, 1.2],
    },
    "analysis": {
        "calibrate_splits": ["train", "val"],  # truth p only, never test
        "grade_splits": ["test", "val"],       # test = official grading; val = reference
    },
    "outputs": {"dir": "outputs"},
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
        raise SystemExit("PyYAML is required (pip install -r requirements.txt)")
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"config file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    cfg = deep_merge(DEFAULTS, user)
    if cfg["intensity"]["rule"] not in ("quantile", "custom", "two_dimensional"):
        raise SystemExit(f"intensity.rule must be quantile|custom|two_dimensional, got {cfg['intensity']['rule']}")
    if cfg["pred_masks"]["source"] not in ("model", "synthetic"):
        raise SystemExit(f"pred_masks.source must be model|synthetic, got {cfg['pred_masks']['source']}")
    qs = cfg["intensity"]["quantile_rule"]["q"]
    if len(qs) != 3 or not all(0.0 < float(x) < 1.0 for x in qs) or not (qs[0] < qs[1] < qs[2]):
        raise SystemExit(f"intensity.quantile_rule.q must be 3 increasing values in (0,1), got {qs}")
    for key in ("custom_thresholds_pct", "fallback_thresholds_pct"):
        t = cfg["intensity"][key]
        if len(t) != 3 or not (0.0 < float(t[0]) < float(t[1]) < float(t[2]) < 100.0):
            raise SystemExit(f"intensity.{key} must be 3 increasing percentages in (0,100), got {t}")
    if "test" in cfg["analysis"]["calibrate_splits"]:
        raise SystemExit("analysis.calibrate_splits must NOT contain 'test' - thresholds are never calibrated on the test set")
    return cfg

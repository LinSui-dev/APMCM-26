"""Configuration loading (YAML merged over code defaults).

Same merge structure as p1-unet-fusion/unet_fusion/config.py (defaults + YAML
deep-merge) so the data/split sections can be reused verbatim. The existing
pipeline modules themselves are imported READ-ONLY via sys.path (common.py)
and are never modified.

Invariants encoded here:
  * the split CSV is loaded from an EXISTING file and hard-checked
    (684 train / 160 val / 156 test) in full mode - never re-created;
  * in full mode a missing WorldCover raster is a hard error (the user must
    place a regional crop under worldcover.paths); in smoke mode the optical
    KMeans fallback is allowed and every artifact is marked NOT OFFICIAL;
  * in full mode a missing prediction mask is a hard error - this pipeline
    never invents masks and never re-trains.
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
    # Root of the read-only p1-unet-fusion package. None -> resolved relative
    # to this delivery directory: <workspace>/p1-unet-fusion.
    "unet_fusion_root": None,
    "data": {
        # Windows work-computer defaults (forward slashes are fine on Windows).
        # The code reads the INNER zips directly - the official root archives
        # are never extracted. A plain extracted directory works too; several
        # directories can be joined with ';' (used by local smoke runs).
        "optical_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 2/Problem A Dataset 2/Dataset/pre-disaster optical images.zip",
        "sar_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 1/Problem A Dataset 1/Dataset/post-disaster SAR images.zip",
        "label_source": "D:/Grok_working_space/apmcm-26/Problem A Dataset 1/Problem A Dataset 1/Dataset/label information.zip",
        # File stems WITHOUT extension; {id} is replaced by the 4-digit id.
        "optical_template": "before_s2_{id}",
        "sar_template": "after_gf3_hh_{id}",
        "label_template": "label_{id}",
        # Georeferencing backend for the patch files: auto = rasterio if
        # importable, else the pure-Pillow TIFF-tag parser.
        "backend": "auto",
        # Optional per-file disk cache (copies single files out of the zip).
        "cache_dir": None,
        "ram_cache": False,
        # Anomaly patches: recorded/flagged ONLY - labels are never changed and
        # the patches are never removed from any set. 1225 is recorded for the
        # audit but must NOT be used as a high-confidence "pre-existing water
        # labeled 1" example. The code re-reads the split CSV at startup and
        # logs the actual placement of every anomaly id.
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
        # Last-resort constants used ONLY when a file has no usable geotags.
        "fallback_pixel_deg": 8.333e-5,
        "fallback_lat_deg": 28.8,
        # If the label file lacks georeferencing: use the SAR georef of the
        # same id (same convention as the official area numbers).
        "label_georef_fallback": "use_sar",
    },
    "split": {
        # The EXISTING spatial split (684 train / 160 val / 156 test) is loaded
        # from this CSV - it is never re-created.
        "split_csv": "D:/Grok_working_space/apmcm-26/p1-sar-baseline/outputs/run_20261126_180431/split/spatial_split.csv",
        # Hard check: the CSV must contain exactly these counts, otherwise the
        # pipeline refuses to start (no silent re-splitting).
        "expected_counts": {"train": 684, "val": 160, "test": 156},
        # ONLY for smoke runs on a subset of patches (results stay marked
        # NOT OFFICIAL).
        "allow_subset": False,
    },
    "pred_masks": {
        # source: "model"  = read the exported concat-U-Net masks
        #         "synthetic" = label + fixed-seed flips (SMOKE ONLY)
        "source": "model",
        # Directory template of the exported masks (concat model, RAY is
        # re-running the evaluation with save_pred_masks on). {split} is
        # replaced by test/val; files are pred_{id}.npy (256x256 uint8 0/1).
        "dir_template": "D:/Grok_working_space/apmcm-26/p1-unet-fusion/outputs/concat_pred_masks/from_20261126_235633/{split}",
        "synthetic": {"seed": 20261127, "flip_p": 0.03},
    },
    "worldcover": {
        # ESA WorldCover 10 m GeoTIFF tiles (EPSG:4326) or a directory that is
        # scanned recursively for *.tif. The README explains how to prepare a
        # regional crop on the work computer. [] -> WorldCover unavailable.
        "paths": [],
        "nodata": 0,
    },
    "proxy": {
        # mode: "worldcover" (required), "optical_kmeans" (fallback proxy), or
        # "auto": WorldCover when its paths are readable; else optical KMeans
        # in SMOKE runs / hard error in FULL runs.
        "mode": "auto",
        # Fixed-seed Lloyd KMeans on the pre-disaster optical RGB. Clusters are
        # an OPTICAL CLUSTERING PROXY, not land-cover classes.
        "kmeans": {"k": 4, "seed": 42, "max_iter": 100, "n_init": 5},
    },
    "analysis": {
        # test = the official stratification; val = reference only (its numbers
        # are NOT official). train is never evaluated.
        "splits": ["test", "val"],
        # The land-cover proxy is sampled onto THIS grid and all area
        # contributions use THIS grid's per-row pixel areas (single consistent
        # grid, row/col aligned with label and prediction - no resampling).
        # "sar" = the prediction-mask grid (default, per the locked convention).
        "grid": "sar",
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
    # sanity checks on the merged config
    if cfg["proxy"]["mode"] not in ("worldcover", "optical_kmeans", "auto"):
        raise SystemExit(f"proxy.mode must be worldcover|optical_kmeans|auto, got {cfg['proxy']['mode']}")
    if cfg["pred_masks"]["source"] not in ("model", "synthetic"):
        raise SystemExit(f"pred_masks.source must be model|synthetic, got {cfg['pred_masks']['source']}")
    if not 4 <= int(cfg["proxy"]["kmeans"]["k"]) <= 6:
        raise SystemExit("proxy.kmeans.k must be in 4..6")
    if cfg["analysis"]["grid"] not in ("sar", "label"):
        raise SystemExit(f"analysis.grid must be sar|label, got {cfg['analysis']['grid']}")
    return cfg

"""Stratified FP/FN statistics per (merged) land-cover class.

Definitions (pixel counts are on the shared 256x256 row/col grid; the class map
is sampled onto the SAME grid - no resampling, no reprojection of the label):

  per class s:  TP_s = |label=1 & pred=1 & s|, FP_s = |label=0 & pred=1 & s|
                FN_s = |label=1 & pred=0 & s|, TN_s = |label=0 & pred=0 & s|
  Precision_s = TP_s/(TP_s+FP_s), Recall_s = TP_s/(TP_s+FN_s),
  IoU_s       = TP_s/(TP_s+FP_s+FN_s)
  -> zero denominators are written as EMPTY strings in the CSVs (never filled
     from memory, never set to the empty-agreement convention: that convention
     is patch-wide in the official metrics, not per class).

Area contributions (m^2 -> km^2 in the tables) accumulate per-row pixel areas
of the analysis grid's OWN georeferencing (~75 m2/px at ~29N, computed per
file, never a hard-coded constant):
  A(FP_s) = sum_rows n_r(FP_s) * A_pix(row)   [grid georef]
  A(FN_s) = sum_rows n_r(FN_s) * A_pix(row)   [grid georef]
  DeltaA_s = A(FP_s) - A(FN_s)      >0: the class pushes the total estimate UP
                                    <0: the class pulls it DOWN
  share_s = |DeltaA_s| / sum_s |DeltaA_s|     (over classes only)

The default analysis grid is the SAR/prediction-mask grid ("sar"), so one
single georeferencing is used for the whole stratification (no mixing of two
georefs in one area set). The 9 narrow E-W pixel labels are in TRAIN, not in
test/val, so test/val stratification is unaffected by them.

Land-cover class merging (ESA WorldCover 10 m official codes):
  10 tree cover, 20 shrubland, 30 grassland  -> forest_shrub_grass (乔木/灌草)
  40 cropland                                -> cropland           (农田)
  50 built-up                                -> built_up           (建成区)
  60 bare / sparse vegetation                -> bare               (裸地)
  80 permanent water, 90 herbaceous wetland,
  95 mangroves                               -> water_wetland      (永久水体/湿地)
  70 snow/ice, 100 moss/lichen, any other
  undefined value                            -> other              (其他)
  0 (nodata) -> excluded from the stratification, counted as nodata only.
"""
from __future__ import annotations

import numpy as np

# (key, human label, WorldCover codes) - order is the table order.
CLASSES: list[tuple[str, str, tuple[int, ...]]] = [
    ("forest_shrub_grass", "乔木/灌草 (WorldCover 10+20+30)", (10, 20, 30)),
    ("cropland", "农田 (WorldCover 40)", (40,)),
    ("built_up", "建成区 (WorldCover 50)", (50,)),
    ("bare", "裸地 (WorldCover 60)", (60,)),
    ("water_wetland", "永久水体/湿地 (WorldCover 80+90+95)", (80, 90, 95)),
    ("other", "其他 (WorldCover 70/100/未定义值)", (70, 100)),
]

_NODATA = -1

SUMMARY_FIELDS = [
    "split", "class", "class_label", "n_patches_with_pixels", "n_pixels",
    "tp", "fp", "fn", "tn", "precision", "recall", "iou",
    "a_fp_km2", "a_fn_km2", "delta_a_km2", "share_abs_pct",
    "nodata_pixels",
]

PERPATCH_FIELDS = [
    "id", "split", "is_known_anomaly", "anomaly_note",
    "class", "class_label", "n_pixels",
    "tp", "fp", "fn", "tn", "precision", "recall", "iou",
    "a_fp_km2", "a_fn_km2", "delta_a_km2",
]

CLUSTER_FIELDS = ["id", "split", "is_known_anomaly", "anomaly_note",
                  "dominant_cluster"]


def class_table() -> list[dict]:
    return [
        {"key": k, "label": lbl, "worldcover_codes": ",".join(str(c) for c in codes)}
        for k, lbl, codes in CLASSES
    ]


def map_worldcover_classes(arr: np.ndarray) -> np.ndarray:
    """WorldCover code array -> merged class ids in [0, n_classes), -1 = nodata."""
    arr = np.asarray(arr, dtype=np.int64)
    out = np.full(arr.shape, _NODATA, np.int32)
    other_idx = len(CLASSES) - 1
    known = {0}
    for idx, (_key, _lbl, codes) in enumerate(CLASSES):
        for code in codes:
            known.add(int(code))
            out[arr == int(code)] = idx
    out[(arr != 0) & ~np.isin(arr, list(known))] = other_idx
    return out


def _ratio(num: int, den: int):
    """Ratio with the zero-denominator -> '' rule (never a memorized number)."""
    return round(num / den, 8) if den else ""


def stratify_patch(pid: int, split_name: str, is_anomaly: bool, anomaly_note: str,
                   label: np.ndarray, pred: np.ndarray, cls_map: np.ndarray,
                   row_areas: np.ndarray,
                   scheme: list[tuple[str, str, tuple[int, ...]]] | None = None) -> list[dict]:
    """One row per class for one patch. cls_map holds ids 0..len(scheme)-1
    (WorldCover merged classes, or optical cluster ids in the fallback), with
    -1 = nodata. `scheme` defaults to the WorldCover class scheme."""
    scheme = CLASSES if scheme is None else scheme
    label_b = np.asarray(label, dtype=bool)
    pred_b = np.asarray(pred, dtype=bool)
    rows = []
    for idx, (key, lbl, _codes) in enumerate(scheme):
        sel = cls_map == idx
        n = int(sel.sum())
        y = label_b[sel]
        p = pred_b[sel]
        tp = int((y & p).sum())
        fp = int((~y & p).sum())
        fn = int((y & ~p).sum())
        tn = int((~y & ~p).sum())
        a_fp = float((~label_b & pred_b & sel).sum(axis=1) @ row_areas) / 1e6
        a_fn = float((label_b & ~pred_b & sel).sum(axis=1) @ row_areas) / 1e6
        rows.append({
            "id": pid,
            "split": split_name,
            "is_known_anomaly": int(is_anomaly),
            "anomaly_note": anomaly_note,
            "class": key,
            "class_label": lbl,
            "n_pixels": n,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "iou": _ratio(tp, tp + fp + fn),
            "a_fp_km2": round(a_fp, 8),
            "a_fn_km2": round(a_fn, 8),
            "delta_a_km2": round(a_fp - a_fn, 8),
        })
    return rows


def summarize_split(perpatch_rows: list[dict], split_name: str,
                    scheme: list[tuple[str, str, tuple[int, ...]]] | None = None) -> list[dict]:
    """Pool per-class stats over one split + the overall (all valid pixels) row.

    The overall row is CONTEXT ONLY (computed from the same exported masks) -
    the locked official P1 numbers remain authoritative and are never
    recomputed or replaced by this pipeline.
    """
    scheme = CLASSES if scheme is None else scheme
    out = []
    total_abs_delta = 0.0
    for key, lbl, _codes in scheme:
        rows = [r for r in perpatch_rows if r["class"] == key]
        n_px = sum(r["n_pixels"] for r in rows)
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        tn = sum(r["tn"] for r in rows)
        a_fp = sum(r["a_fp_km2"] for r in rows)
        a_fn = sum(r["a_fn_km2"] for r in rows)
        delta = a_fp - a_fn
        total_abs_delta += abs(delta)
        out.append({
            "split": split_name, "class": key, "class_label": lbl,
            "n_patches_with_pixels": sum(1 for r in rows if r["n_pixels"] > 0),
            "n_pixels": n_px, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "iou": _ratio(tp, tp + fp + fn),
            "a_fp_km2": round(a_fp, 8),
            "a_fn_km2": round(a_fn, 8),
            "delta_a_km2": round(delta, 8),
            "share_abs_pct": "",  # filled below
            "nodata_pixels": 0,   # filled below
        })
    # share over classes (overall row excluded from the normalizer)
    if total_abs_delta > 0:
        for r in out:
            r["share_abs_pct"] = round(100.0 * abs(r["delta_a_km2"]) / total_abs_delta, 4)
    # overall row (all valid pixels, any class): context only
    n_px = sum(r["n_pixels"] for r in perpatch_rows)
    tp = sum(r["tp"] for r in perpatch_rows)
    fp = sum(r["fp"] for r in perpatch_rows)
    fn = sum(r["fn"] for r in perpatch_rows)
    tn = sum(r["tn"] for r in perpatch_rows)
    a_fp = sum(r["a_fp_km2"] for r in perpatch_rows)
    a_fn = sum(r["a_fn_km2"] for r in perpatch_rows)
    out.append({
        "split": split_name, "class": "overall_valid_pixels",
        "class_label": "全部有效像元（仅上下文参考，不是正式指标）",
        "n_patches_with_pixels": len(perpatch_rows),
        "n_pixels": n_px, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "iou": _ratio(tp, tp + fp + fn),
        "a_fp_km2": round(a_fp, 8),
        "a_fn_km2": round(a_fn, 8),
        "delta_a_km2": round(a_fp - a_fn, 8),
        "share_abs_pct": "",
        "nodata_pixels": 0,
    })
    return out


def nodata_counts(cls_map: np.ndarray) -> int:
    return int((cls_map == _NODATA).sum())

"""Metrics for P1 (label convention: 1 = newly flooded).

DERIVED FROM the SAR baseline (`p1-sar-baseline/sar_baseline/metrics.py`) so
that both pipelines report the exact same definitions. The baseline was the
author of the definitions below. Two deliberate changes only:

  1. `mean_abs_rel_err` (mean of |rel_err| over patches) is ADDED to the area
     summary and to the strata rows. This is the FORMAL relative area error
     for the problem: the signed `mean_rel_err` can cancel positives against
     negatives and must not be reported on its own as the headline metric.
  2. The latitude note in the docstring now says ~75 m^2 (this dataset sits at
     ~29 deg N), not the equator-scale ~86 m^2. The computation itself is
     unchanged (per-file georeferencing, never a hard-coded constant).

Per patch p, with y=true label, y_hat=prediction:

    TP = |y=1 & y_hat=1|   FP = |y=0 & y_hat=1|
    FN = |y=1 & y_hat=0|   TN = |y=0 & y_hat=0|

Pixel level:
    Precision = TP / (TP+FP)          (0 if nothing predicted AND label non-empty)
    Recall    = TP / (TP+FN)          (0 if label non-empty and nothing found)
    F1        = 2PR / (P+R)
    IoU       = TP / (TP+FP+FN)       (Dice = 2TP / (2TP+FP+FN))
    Accuracy  = (TP+TN) / N           (reported as an appendix, never used for selection)

Empty-patch convention: when TP+FP+FN = 0 (neither the label nor the
prediction marks any flood pixel) the patch is a correct "no new flooding"
agreement and Precision = Recall = F1 = IoU = Dice = 1. Patches with such
agreement are counted and flagged, and a secondary macro mean over the
remaining "active" patches is also reported.

Area level (per patch, using each image's own georeferencing):
    A_true(p) = sum over rows of (#label-1 pixels in row) * A_pix(row)   [label georef]
    A_pred(p) = same with predicted pixels                                [SAR georef]
    e(p)  = A_pred(p) - A_true(p)                         signed error, m^2
    r(p)  = e(p) / max(A_true(p), a0(p))                  relative error
    a0(p) = one-pixel area at the patch center (~75 m^2 at ~29 deg N) - the
            denominator for EMPTY patches, so tiny true areas do not blow up r(p).
Aggregates: mean signed error (bias), MAE = mean|e|, RMSE = sqrt(mean e^2),
all computed per patch and then averaged; plus
    mean_abs_rel_err = mean |r(p)|                      (FORMAL relative area error)
    mean_rel_err     = mean r(p)                        (secondary; may cancel)
    total relative error = (sum A_pred - sum A_true) / sum A_true.
Stratification: all aggregates are also reported per stratum of the true
flooded fraction (share of label-1 pixels in the patch).

Boundary level (optional): F1 on the 1-pixel boundary rings of label and
prediction (dilation minus erosion).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .georef import area_of_mask_m2, one_pixel_area_m2


def confusion(y: np.ndarray, p: np.ndarray) -> tuple[int, int, int, int]:
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=bool)
    tp = int(np.logical_and(y, p).sum())
    fp = int(np.logical_and(~y, p).sum())
    fn = int(np.logical_and(y, ~p).sum())
    tn = int(np.logical_and(~y, ~p).sum())
    return tp, fp, fn, tn


def pixel_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    pos = tp + fn
    pred = tp + fp
    empty_agreement = (tp + fp + fn) == 0
    precision = tp / pred if pred else (1.0 if empty_agreement else 0.0)
    recall = tp / pos if pos else (1.0 if empty_agreement else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    acc = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "dice": float(dice),
        "accuracy": float(acc),
        "empty_agreement": bool(empty_agreement),
    }


def boundary_f1(y: np.ndarray, p: np.ndarray) -> float:
    """F1 on 1-pixel boundary rings. Both-empty -> 1.0, one-empty -> 0.0."""
    by = ndimage.binary_dilation(y) & ~ndimage.binary_erosion(y)
    bp = ndimage.binary_dilation(p) & ~ndimage.binary_erosion(p)
    ny, npix = int(by.sum()), int(bp.sum())
    if ny == 0 and npix == 0:
        return 1.0
    inter = int(np.logical_and(by, bp).sum())
    if inter == 0:
        return 0.0
    prec = inter / npix if npix else 0.0
    rec = inter / ny if ny else 0.0
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def area_errors(true_area: float, pred_area: float, one_px: float) -> dict:
    err = pred_area - true_area
    denom = max(true_area, one_px)
    rel = err / denom if denom > 0 else 0.0
    return {"err_m2": float(err), "abs_err_m2": float(abs(err)),
            "rel_err": float(rel), "rel_denom_m2": float(denom)}


def stratum_of(frac_pct: float, bins: list) -> str:
    """Stratum label for the true flooded fraction (share of label-1 pixels
    in the patch, %). Bins are (lo, hi] percent; first bin [0,0] = empty."""
    if frac_pct <= 0:
        return "0% (empty)"
    for lo, hi in bins:
        if hi is not None and hi <= 0:
            continue
        hi_eff = 100.0 if hi is None or hi > 100 else float(hi)
        if float(lo) < frac_pct <= hi_eff:
            return f"(0,{hi_eff:g}]%" if float(lo) == 0 else f"[{lo},{hi_eff:g}]%"
    return "other"


def per_patch_row(*, pid: int, split_name: str, y: np.ndarray, pred: np.ndarray,
                  g_sar, g_lab, one_px: float, is_anomaly: bool,
                  center_lon: float, center_lat: float, cfg: dict) -> dict:
    lab_bool = y > 0
    pred_bool = np.asarray(pred, dtype=bool)
    tp, fp, fn, tn = confusion(lab_bool, pred_bool)
    pm = pixel_metrics(tp, fp, fn, tn)
    true_area = area_of_mask_m2(lab_bool, g_lab)
    pred_area = area_of_mask_m2(pred_bool, g_sar)
    ae = area_errors(true_area, pred_area, one_px)
    frac_pct = 100.0 * lab_bool.mean()
    row = {
        "id": pid,
        "split": split_name,
        "is_known_anomaly": int(bool(is_anomaly)),
        "center_lon": center_lon,
        "center_lat": center_lat,
        "label_sum": int(lab_bool.sum()),
        "pred_sum": int(pred_bool.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": pm["precision"], "recall": pm["recall"], "f1": pm["f1"],
        "iou": pm["iou"], "dice": pm["dice"], "accuracy": pm["accuracy"],
        "empty_agreement": int(pm["empty_agreement"]),
        "true_area_m2": true_area, "pred_area_m2": pred_area,
        "one_px_area_m2": one_px,
        "err_m2": ae["err_m2"], "abs_err_m2": ae["abs_err_m2"],
        "rel_err": ae["rel_err"], "rel_denom_m2": ae["rel_denom_m2"],
        "true_frac_pct": frac_pct,
        "stratum": stratum_of(frac_pct, cfg["evaluate"]["strata_pct"]),
    }
    if cfg["evaluate"].get("boundary_metrics", True):
        row["boundary_f1"] = boundary_f1(lab_bool, pred_bool)
    return row


def summarize(rows: list[dict], cfg: dict, split_name: str) -> tuple[list[dict], list[dict]]:
    """Aggregate per-patch rows into (summary rows, strata rows)."""
    out: list[dict] = []

    def add(section: str, metric: str, value, unit: str = ""):
        out.append({"section": section, "metric": metric,
                    "value": round(float(value), 8) if isinstance(value, (int, float)) else value,
                    "unit": unit})

    n = len(rows)
    add("pixel", "n_patches", n)
    if n == 0:
        return out, []

    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    tn = sum(r["tn"] for r in rows)
    pm = pixel_metrics(tp, fp, fn, tn)
    for k in ("precision", "recall", "f1", "iou", "dice", "accuracy"):
        add("pixel_pooled", k, pm[k])

    for k in ("precision", "recall", "f1", "iou", "dice"):
        add("pixel_macro", k, float(np.mean([r[k] for r in rows])))
    active = [r for r in rows if not r["empty_agreement"]]
    add("pixel", "n_empty_agreement_patches", n - len(active))
    if active:
        for k in ("f1", "iou", "dice"):
            add("pixel_macro_active", k, float(np.mean([r[k] for r in active])))
        add("pixel", "n_active_patches", len(active))

    if cfg["evaluate"].get("boundary_metrics", True):
        add("boundary", "mean_boundary_f1", float(np.mean([r["boundary_f1"] for r in rows])))

    errs = np.array([r["err_m2"] for r in rows])
    abs_errs = np.abs(errs)
    rels = np.array([r["rel_err"] for r in rows])
    add("area", "n_patches", n)
    add("area", "mean_signed_err_m2", float(errs.mean()), "m^2")
    add("area", "mae_m2", float(abs_errs.mean()), "m^2")
    add("area", "rmse_m2", float(np.sqrt(np.mean(errs ** 2))), "m^2")
    add("area", "median_abs_err_m2", float(np.median(abs_errs)), "m^2")
    add("area", "mae_km2", float(abs_errs.mean()) / 1e6, "km^2")
    add("area", "rmse_km2", float(np.sqrt(np.mean(errs ** 2))) / 1e6, "km^2")
    add("area", "mean_rel_err", float(rels.mean()), "denom=max(A_true,a0)")
    add("area", "mean_abs_rel_err", float(np.abs(rels).mean()), "denom=max(A_true,a0) [FORMAL]")
    total_true = sum(r["true_area_m2"] for r in rows)
    total_pred = sum(r["pred_area_m2"] for r in rows)
    add("area", "total_true_km2", total_true / 1e6, "km^2")
    add("area", "total_pred_km2", total_pred / 1e6, "km^2")
    if total_true > 0:
        add("area", "total_rel_err", (total_pred - total_true) / total_true, "denom=sum(A_true)")
        add("area", "total_signed_err_km2", (total_pred - total_true) / 1e6, "km^2")
    add("area", "one_pixel_area_reference_m2", float(np.mean([r["one_px_area_m2"] for r in rows])), "m^2 (mean a0)")

    # stratification by true flooded fraction
    bins = cfg["evaluate"]["strata_pct"]
    strata_order = ["0% (empty)"] + [
        f"(0,{min(float(hi),100.0):g}]%" if float(lo) == 0 else f"[{lo},{min(float(hi),100.0):g}]%"
        for lo, hi in bins if (hi is not None and hi > 0)
    ]
    groups: dict[str, list[dict]] = {s: [] for s in strata_order}
    for r in rows:
        groups.setdefault(r["stratum"], []).append(r)
    strata_rows = []
    for s in strata_order:
        grp = groups.get(s, [])
        m = len(grp)
        if m == 0:
            continue
        e = np.array([r["err_m2"] for r in grp])
        tt = sum(r["true_area_m2"] for r in grp)
        tp_ = sum(r["pred_area_m2"] for r in grp)
        strata_rows.append({
            "split": split_name,
            "stratum": s,
            "n_patches": m,
            "mean_f1": float(np.mean([r["f1"] for r in grp])),
            "mean_iou": float(np.mean([r["iou"] for r in grp])),
            "mean_signed_err_m2": float(e.mean()),
            "mae_m2": float(np.abs(e).mean()),
            "rmse_m2": float(np.sqrt(np.mean(e ** 2))),
            "mean_rel_err": float(np.mean([r["rel_err"] for r in grp])),
            "mean_abs_rel_err": float(np.mean([abs(r["rel_err"]) for r in grp])),
            "total_true_km2": tt / 1e6,
            "total_pred_km2": tp_ / 1e6,
            "total_rel_err": (tp_ - tt) / tt if tt > 0 else None,
            "mean_boundary_f1": float(np.mean([r["boundary_f1"] for r in grp]))
            if cfg["evaluate"].get("boundary_metrics", True) else None,
        })
    return out, strata_rows

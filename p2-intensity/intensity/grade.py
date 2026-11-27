"""Per-patch grading: truth grade vs predicted grade, transitions, critical
units.

Per patch p:
  A_new_true  = area of label-1 pixels under the LABEL georef    (km^2)
  A_study_t   = full patch area under the LABEL georef            (km^2)
  p_true      = 100 * A_new_true / A_study_t                      (percent)
  A_new_pred  = area of pred-1 pixels under the SAR georef        (km^2)
  A_study_p   = full patch area under the SAR georef              (km^2)
  p_pred      = 100 * A_new_pred / A_study_p                      (percent)

So A_new and A_study of each grade always share ONE georeferencing ("the
mask's own georef" convention) - the two georefs are never mixed within one
area set. A_study is computed per patch (patch footprints vary slightly in
metric area), never as a hard-coded constant.

Grades: general / relatively_strong / strong / extremely_strong from
calibrate.grade() with the calibrated tau (never calibrated on test).
Critical unit: |p_pred - nearest tau| <= critical_window_pp.
"""
from __future__ import annotations

import numpy as np

from .calibrate import LEVEL_EN, LEVEL_ZH, LEVELS, grade

GRADING_FIELDS = [
    "id", "split", "is_known_anomaly", "anomaly_note",
    "a_true_km2", "a_study_true_km2", "p_true_pct",
    "grade_true", "grade_true_name",
    "a_pred_km2", "a_study_pred_km2", "p_pred_pct",
    "grade_pred", "grade_pred_name",
    "nearest_tau_pct", "dist_to_nearest_tau_pp", "is_critical",
    "grade_changed",
]


def patch_row(pid: int, split_name: str, label: np.ndarray, pred: np.ndarray,
              g_lab, g_sar, calib: dict, critical_pp: float,
              is_anomaly: bool, anomaly_note: str) -> dict:
    from unet_fusion import georef

    lab_b = np.asarray(label, dtype=bool)
    pred_b = np.asarray(pred, dtype=bool)
    areas_lab = georef.row_areas_m2(g_lab)
    areas_sar = georef.row_areas_m2(g_sar)
    a_true = float(georef.area_of_mask_m2(lab_b, g_lab)) / 1e6
    a_pred = float(georef.area_of_mask_m2(pred_b, g_sar)) / 1e6
    a_study_true = float(label.shape[1] * areas_lab.sum()) / 1e6
    a_study_pred = float(pred.shape[1] * areas_sar.sum()) / 1e6
    p_true = 100.0 * a_true / a_study_true if a_study_true > 0 else 0.0
    p_pred = 100.0 * a_pred / a_study_pred if a_study_pred > 0 else 0.0

    tau = calib["tau_pct"]
    a_lower = calib["a_lower_km2"]
    g_true = grade(p_true, a_true, tau, a_lower)
    g_pred = grade(p_pred, a_pred, tau, a_lower)

    dists = [abs(p_pred - t) for t in tau]
    j = int(np.argmin(dists))
    is_critical = bool(dists[j] <= float(critical_pp))

    return {
        "id": pid, "split": split_name,
        "is_known_anomaly": int(is_anomaly), "anomaly_note": anomaly_note,
        "a_true_km2": round(a_true, 8), "a_study_true_km2": round(a_study_true, 8),
        "p_true_pct": round(p_true, 6), "grade_true": g_true,
        "grade_true_name": LEVELS[g_true] + f" ({LEVEL_EN[LEVELS[g_true]]} / {LEVEL_ZH[LEVELS[g_true]]})",
        "a_pred_km2": round(a_pred, 8), "a_study_pred_km2": round(a_study_pred, 8),
        "p_pred_pct": round(p_pred, 6), "grade_pred": g_pred,
        "grade_pred_name": LEVELS[g_pred] + f" ({LEVEL_EN[LEVELS[g_pred]]} / {LEVEL_ZH[LEVELS[g_pred]]})",
        "nearest_tau_pct": round(float(tau[j]), 6),
        "dist_to_nearest_tau_pp": round(float(dists[j]), 6),
        "is_critical": int(is_critical),
        "grade_changed": int(g_true != g_pred),
    }


def transition_matrix(rows: list[dict], from_col: str = "grade_true",
                      to_col: str = "grade_pred") -> np.ndarray:
    m = np.zeros((4, 4), dtype=int)
    for r in rows:
        m[int(r[from_col]), int(r[to_col])] += 1
    return m


def transition_summary(m: np.ndarray, n_rows: int) -> dict:
    n_changed = int(m.sum() - np.trace(m))
    return {
        "n_units": n_rows,
        "n_grade_changed": n_changed,
        "share_grade_changed": round(n_changed / n_rows, 6) if n_rows else "",
    }

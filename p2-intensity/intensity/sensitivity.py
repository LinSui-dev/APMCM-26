"""Error / uncertainty propagation into the four-level classification.

Scenarios (applied to the PREDICTED quantities only; tau and A_study stay
fixed; the test-set binarization threshold is NEVER touched):

  * p_shift_±5/±10pp: p'_pred = clamp(p_pred + s, 0, 100), A_new unchanged,
    regrade -> transition matrices and the number of units changing level
    (vs the unperturbed predicted grade, and vs the truth grade);
  * area_scale_0.8/1.2: A'_new = f * A_new_pred; p'_pred = 100 * A'_new /
    A_study_pred; for the 2-D rule A'_new also meets the lower bounds,
    regrade -> same outputs.

Outputs: long-format shift rows (one row per changed unit per scenario) and a
summary table per split.
"""
from __future__ import annotations

import numpy as np

from .calibrate import LEVELS, grade

SHIFT_FIELDS = [
    "split", "scenario", "id",
    "from_grade", "from_grade_name", "to_grade", "to_grade_name",
    "p_orig_pct", "p_pert_pct", "a_orig_km2", "a_pert_km2",
]

SUMMARY_FIELDS = [
    "split", "scenario", "n_units",
    "n_changed_vs_pred", "pct_changed_vs_pred",
    "n_changed_vs_truth", "pct_changed_vs_truth",
]


def run_sensitivity(rows: list[dict], calib: dict, scfg: dict,
                    split_name: str) -> tuple[list[dict], list[dict]]:
    tau = calib["tau_pct"]
    a_lower = calib["a_lower_km2"]
    shift_rows: list[dict] = []
    summary_rows: list[dict] = []
    n = len(rows)

    scenarios = [("p_shift", s) for s in scfg["p_shifts_pp"]] + \
                [("area_scale", f) for f in scfg["area_scales"]]

    for kind, val in scenarios:
        if kind == "p_shift":
            scenario = f"p_shift_{float(val):+.0f}pp"
        else:
            scenario = f"area_scale_{float(val):g}"
        n_ch_vs_pred = 0
        n_ch_vs_truth = 0
        for r in rows:
            a_orig = float(r["a_pred_km2"])
            p_orig = float(r["p_pred_pct"])
            if kind == "p_shift":
                p_pert = min(100.0, max(0.0, p_orig + float(val)))
                a_pert = a_orig
            else:
                a_pert = a_orig * float(val)
                study = float(r["a_study_pred_km2"])
                p_pert = 100.0 * a_pert / study if study > 0 else 0.0
            g_new = grade(p_pert, a_pert, tau, a_lower)
            if g_new != int(r["grade_pred"]):
                n_ch_vs_pred += 1
                shift_rows.append({
                    "split": split_name, "scenario": scenario, "id": r["id"],
                    "from_grade": int(r["grade_pred"]),
                    "from_grade_name": LEVELS[int(r["grade_pred"])],
                    "to_grade": g_new, "to_grade_name": LEVELS[g_new],
                    "p_orig_pct": round(p_orig, 6), "p_pert_pct": round(p_pert, 6),
                    "a_orig_km2": round(a_orig, 8), "a_pert_km2": round(a_pert, 8),
                })
            if g_new != int(r["grade_true"]):
                n_ch_vs_truth += 1
        summary_rows.append({
            "split": split_name, "scenario": scenario, "n_units": n,
            "n_changed_vs_pred": n_ch_vs_pred,
            "pct_changed_vs_pred": round(100.0 * n_ch_vs_pred / n, 4) if n else "",
            "n_changed_vs_truth": n_ch_vs_truth,
            "pct_changed_vs_truth": round(100.0 * n_ch_vs_truth / n, 4) if n else "",
        })
    return shift_rows, summary_rows

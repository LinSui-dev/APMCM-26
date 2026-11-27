"""Threshold calibration + the four-level grading rule.

Core metric: A_new (km^2) and p = A_new / A_study (percent), where A_study is
the FULL patch area (all pixels of the 256x256 patch under the same
georeferencing as A_new: label georef for truth, SAR georef for the
prediction).

Calibration (per the locked discipline):
  * ONLY train+val TRUTH p (labels, label georef) is used; the test set NEVER
    participates in threshold selection;
  * default rule: quantiles q=[0.50, 0.75, 0.90] of train+val truth p with
    np.quantile(method='linear') - reproducible, written down. Rationale:
    "general" = below the calibration median (the typical patch), the top 10%
    = extremely strong (rare, catastrophic patches), and no arbitrary integer
    percentages are imposed on the data;
  * rule=custom: user-specified tau;
  * rule=two_dimensional: p primary + an A_new lower bound per upper level
    (avoids "tiny area but p=100% -> extremely strong"). The lower bounds are
    configurable placeholder constants - NOT official thresholds; in a formal
    run they must be set from the train/val truth A_new distribution or
    explicitly declared as an assumption;
  * degenerate calibration (too few patches, or quantiles not satisfying
    0 < tau1 < tau2 < tau3): fall back to fallback_thresholds_pct placeholder
    constants, log loudly, mark the run NOT OFFICIAL.

The thresholds are OUR operational definition for THIS spatial unit (one
256x256 patch ~= 4.9 km^2 under its own georeferencing). They must NOT be
reused for P3 counties or 1 km grids without re-calibration, and they are NOT
an official standard of any kind.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("intensity")

LEVELS = ("general", "relatively_strong", "strong", "extremely_strong")
LEVEL_ZH = {"general": "一般", "relatively_strong": "较强",
            "strong": "强", "extremely_strong": "极强"}
LEVEL_EN = {"general": "general", "relatively_strong": "relatively strong",
            "strong": "strong", "extremely_strong": "extremely strong"}


def calibrate(truth_rows: list[dict], icfg: dict, log) -> dict:
    """truth_rows: one dict per calibration patch with p_pct (0..100, label
    georef) and a_new_km2. Returns {tau_pct, a_lower_km2, info}."""
    n = len(truth_rows)
    if n == 0:
        raise SystemExit("no calibration patches: train+val truth p is empty "
                         "(check analysis.calibrate_splits and the data sources)")
    rule = icfg["rule"]
    info = {"rule": rule, "n_calibration_patches": n,
            "degenerate": False, "fallback_used": False}

    if rule == "custom":
        tau = [float(x) for x in icfg["custom_thresholds_pct"]]
        info["source"] = ("user-specified custom_thresholds_pct - an operational "
                          "definition chosen by the team, NOT an official standard")
    else:
        qs = [float(x) for x in icfg["quantile_rule"]["q"]]
        method = str(icfg["quantile_rule"]["method"])
        ps = np.array([float(r["p_pct"]) for r in truth_rows])
        tau = [float(x) for x in np.quantile(ps, qs, method=method)]
        info["source"] = (f"quantiles q={qs} (np.quantile method='{method}') of "
                          "train+val TRUTH p (label georef); the test set NEVER "
                          "participates in threshold selection")
        info["tau_quantile_raw_pct"] = tau
        min_n = int(icfg["min_calibration_samples"])
        degenerate = (n < min_n) or (tau[0] <= 0.0) or not (tau[0] < tau[1] < tau[2])
        if degenerate:
            info["degenerate"] = True
            log.warning(
                "threshold calibration DEGENERATE (n=%d, min=%d; tau_raw=%s): "
                "quantiles must satisfy 0 < tau1 < tau2 < tau3",
                n, min_n, tau,
            )
            if icfg["fallback_if_degenerate"]:
                tau = [float(x) for x in icfg["fallback_thresholds_pct"]]
                info["fallback_used"] = True
                info["source"] += (" -> DEGENERATE: fallback_thresholds_pct placeholder "
                                   "constants used; run marked NOT OFFICIAL")
                log.warning("using fallback placeholder thresholds %s (NOT OFFICIAL)", tau)
            else:
                raise SystemExit(
                    "degenerate threshold calibration and fallback_if_degenerate=false; "
                    "refusing to use unstable quantiles"
                )

    a_lower = ([float(x) for x in icfg["two_dim_a_lower_km2"]]
               if rule == "two_dimensional" else None)
    if a_lower is not None:
        info["a_lower_note"] = ("A_new lower bounds are configurable placeholder "
                                "constants (two_dim_a_lower_km2), NOT official "
                                "thresholds; record the actual values used")
    return {"tau_pct": tau, "a_lower_km2": a_lower, "info": info}


def grade(p_pct: float, a_new_km2: float, tau_pct: list[float],
          a_lower_km2: list[float] | None) -> int:
    """0..3 level index. p is primary; with the 2-D rule the A_new lower bound
    of the level must ALSO hold, otherwise the unit cascades down a level."""
    for lev in (2, 1, 0):
        if p_pct >= tau_pct[lev] and (a_lower_km2 is None or a_new_km2 >= a_lower_km2[lev]):
            return lev + 1
    return 0

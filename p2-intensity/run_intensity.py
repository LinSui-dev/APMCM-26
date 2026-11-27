#!/usr/bin/env python3
"""Four-level flood inundation intensity classification for Problem A, P2.

Pipeline: calibrate thresholds on train+val TRUTH p (label georef, test set
never used) -> grade the test (official) and val (reference) patches with both
truth and the exported concat-model masks -> transition matrix -> sensitivity
(p shifts +/-5/10 pp, A_new scales 0.8/1.2) -> critical units -> artifacts.

Never: re-trains, re-runs inference, re-selects the binarization threshold,
re-creates the split, or recomputes the locked official P1 numbers (they are
quoted in run_info.json as reference only).

Usage:
    python run_intensity.py --config configs/smoke.yaml
    python run_intensity.py --config configs/full.yaml
Overrides: --split-csv, --pred-masks-dir, --outputs-dir
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from intensity import calibrate, common, config as cfgmod, grade as grademod, report, sensitivity  # noqa: E402

LOCKED_REFERENCE = {
    "note": "locked official P1 numbers, quoted verbatim from the Res-verified "
            "official comparison (test set n=156, evaluated once). NOT recomputed "
            "by this pipeline; the intensity grading is patch-level post-processing "
            "on top of them and does NOT replace them.",
    "concat": {
        "merged_iou": 0.84943225,
        "precision": 0.93482861,
        "recall": 0.90290020,
        "f1": 0.91858704,
        "mean_abs_rel_err": 0.41515186,
        "pred_total_area_km2": 169.047,
    },
    "dual": {
        "merged_iou": 0.84103351,
        "precision": 0.90637838,
        "recall": 0.92104670,
        "f1": 0.91365367,
        "mean_abs_rel_err": 0.78689700,
        "pred_total_area_km2": 177.872,
    },
    "truth_total_area_km2": 175.072,
    "sar_threshold_baseline": {
        "merged_iou": 0.43351633,
        "mean_abs_rel_err": 29.64031374,
        "pred_total_area_km2": 349.397,
    },
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="YAML config (configs/smoke.yaml or configs/full.yaml)")
    ap.add_argument("--split-csv", help="override split.split_csv")
    ap.add_argument("--pred-masks-dir", help="override pred_masks.dir_template")
    ap.add_argument("--outputs-dir", help="override outputs.dir")
    args = ap.parse_args(argv)

    cfg = cfgmod.load_config(args.config)
    if args.split_csv:
        cfg["split"]["split_csv"] = args.split_csv
    if args.pred_masks_dir:
        cfg["pred_masks"]["dir_template"] = args.pred_masks_dir
    if args.outputs_dir:
        cfg["outputs"]["dir"] = args.outputs_dir

    common.ensure_paths(HERE, cfg)
    from unet_fusion import utils  # read-only reuse

    smoke = bool(cfg.get("smoke", False)) or bool(cfg["split"].get("allow_subset", False))
    run_dir = Path(cfg["outputs"]["dir"])
    run_dir = run_dir / ("smoke" if smoke else "run") / utils.now_ts()
    run_dir.mkdir(parents=True, exist_ok=True)
    log = utils.setup_logging(run_dir / "run_log.txt", "intensity")

    not_official_reasons: list[str] = []
    if cfg.get("smoke"):
        not_official_reasons.append("smoke: true")
    if cfg["split"].get("allow_subset"):
        not_official_reasons.append("split.allow_subset: true (684/160/156 check bypassed)")

    log.info("=== P2 intensity run ===")
    log.info("config: %s | run dir: %s", args.config, run_dir)

    # ---- split: load + hard check (never re-created) ----------------------
    split_of_id, _smoke_split = common.load_split_validated(cfg, log)
    calib_splits = cfg["analysis"]["calibrate_splits"]
    grade_splits = cfg["analysis"]["grade_splits"]
    calib_ids = common.ids_for_splits(split_of_id, calib_splits)
    grade_ids = common.ids_for_splits(split_of_id, grade_splits)
    all_ids = sorted({i for ids in calib_ids.values() for i in ids}
                     | {i for ids in grade_ids.values() for i in ids})

    dataset = common.build_dataset(cfg, all_ids)

    def label_getter(pid):
        lab = dataset.read_label(pid)
        if lab is None:
            log.warning("label file missing for id %d (skipped in smoke mode)", pid)
        return lab

    # ---- prediction masks (needed only for the graded splits) -------------
    masks: dict[str, dict[int, object]] = {}
    for split_name, ids in grade_ids.items():
        masks[split_name] = common.resolve_pred_masks(cfg, split_name, ids, run_dir,
                                                      smoke, label_getter)
        if cfg["pred_masks"]["source"] == "synthetic":
            not_official_reasons.append("pred_masks.source: synthetic (NOT model output)")
        if len(masks[split_name]) < len(ids):
            log.warning("split %s: pred masks available for %d/%d ids",
                        split_name, len(masks[split_name]), len(ids))

    # ---- calibration on train+val TRUTH p only (never test) ---------------
    truth_calib_rows: list[dict] = []
    skipped_calib: list[dict] = []
    for split_name, ids in calib_ids.items():
        for pid in ids:
            label = dataset.read_label(pid)
            if label is None:
                skipped_calib.append({"id": pid, "split": split_name, "reason": "label file missing"})
                if not smoke:
                    raise SystemExit(f"id {pid} ({split_name}): label missing in full mode")
                continue
            g_lab = dataset.read_georef(pid, "label")
            if g_lab is None or not g_lab.ok:
                skipped_calib.append({"id": pid, "split": split_name, "reason": "no usable label georef"})
                if not smoke:
                    raise SystemExit(f"id {pid} ({split_name}): no usable label georef")
                continue
            from unet_fusion import georef
            a_new = float(georef.area_of_mask_m2(np.asarray(label) > 0, g_lab)) / 1e6
            a_study = float(label.shape[1] * georef.row_areas_m2(g_lab).sum()) / 1e6
            p_pct = 100.0 * a_new / a_study if a_study > 0 else 0.0
            truth_calib_rows.append({"id": pid, "split": split_name,
                                     "p_pct": p_pct, "a_new_km2": a_new})
    log.info("calibration patches (train+val truth): %d (skipped: %d)",
             len(truth_calib_rows), len(skipped_calib))
    calib = calibrate.calibrate(truth_calib_rows, cfg["intensity"], log)
    if calib["info"].get("fallback_used") or calib["info"].get("degenerate"):
        not_official_reasons.append(
            "threshold calibration degenerate -> fallback placeholder constants used")
    log.info("calibrated tau (pct): %s | a_lower (km2): %s | rule: %s",
             calib["tau_pct"], calib["a_lower_km2"], calib["info"]["rule"])
    report.write_thresholds(run_dir, calib)

    # ---- grading + sensitivity per graded split ---------------------------
    from unet_fusion import georef
    graded: dict[str, list[dict]] = {}
    transition_matrices: dict[str, object] = {}
    for split_name, ids in grade_ids.items():
        rows: list[dict] = []
        skipped: list[dict] = []
        for pid in ids:
            label = dataset.read_label(pid)
            pred = masks[split_name].get(pid)
            if label is None or pred is None:
                skipped.append({"id": pid, "split": split_name,
                                "reason": "label file missing" if label is None else "pred mask missing"})
                if not smoke:
                    raise SystemExit(f"id {pid} ({split_name}): missing input in full mode")
                continue
            g_lab = dataset.read_georef(pid, "label")
            g_sar = dataset.read_georef(pid, "sar")
            if g_lab is None or not g_lab.ok or g_sar is None or not g_sar.ok:
                skipped.append({"id": pid, "split": split_name, "reason": "no usable georef"})
                if not smoke:
                    raise SystemExit(f"id {pid} ({split_name}): no usable georef")
                continue
            is_anom, note = common.anomaly_flag(cfg, pid)
            if is_anom:
                log.info("anomaly id %d (%s): %s", pid, split_name, note or "(no note)")
            rows.append(grademod.patch_row(
                pid, split_name, label, pred, g_lab, g_sar, calib,
                float(cfg["intensity"]["critical_window_pp"]), is_anom, note))
        matrix = grademod.transition_matrix(rows)
        tsum = grademod.transition_summary(matrix, len(rows))
        shift_rows, sens_summary = sensitivity.run_sensitivity(
            rows, calib, cfg["sensitivity"], split_name)
        report.write_split_artifacts(run_dir, split_name, rows, matrix, tsum,
                                     shift_rows, sens_summary)
        graded[split_name] = rows
        transition_matrices[split_name] = matrix.tolist()
        log.info("split %s: graded %d patches, skipped %d, grade changes %s",
                 split_name, len(rows), len(skipped), tsum)

    # ---- run info ----------------------------------------------------------
    not_official_reasons = list(dict.fromkeys(not_official_reasons))  # dedupe, keep order
    not_official = bool(not_official_reasons)
    run_info = {
        "timestamp": utils.now_ts(),
        "not_official": not_official,
        "not_official_reasons": not_official_reasons,
        "not_official_rule": common.NOT_OFFICIAL_RULES,
        "command": sys.argv,
        "data": {
            "optical_source": cfg["data"]["optical_source"],
            "sar_source": cfg["data"]["sar_source"],
            "label_source": cfg["data"]["label_source"],
            "backend": cfg["data"]["backend"],
        },
        "pred_masks": {
            "source": cfg["pred_masks"]["source"],
            "dir_template": cfg["pred_masks"]["dir_template"],
        },
        "spatial_unit": {
            "unit": "one Attachment-1 patch (256x256 image, one study patch)",
            "a_study_note": "A_study = full patch area under the SAME georef as A_new "
                            "(label georef for truth, SAR georef for prediction); "
                            "computed per patch, never a hard-coded constant "
                            "(~4.9 km2 per patch at ~29N)",
            "threshold_scope": "these thresholds apply to THIS spatial unit only; "
                               "P3 counties / 1 km grids need re-calibration",
            "no_official_thresholds": "the problem statement gives no official "
                                      "thresholds; the calibrated tau are OUR "
                                      "operational definition, not a national standard",
        },
        "calibration": {
            "calibrate_splits": calib_splits,
            "n_calibration_patches": calib["info"]["n_calibration_patches"],
            "rule": calib["info"]["rule"],
            "tau_pct": calib["tau_pct"],
            "a_lower_km2": calib["a_lower_km2"],
            "source": calib["info"]["source"],
            "degenerate": calib["info"]["degenerate"],
            "fallback_used": calib["info"]["fallback_used"],
            "skipped_calib": skipped_calib,
        },
        "sensitivity": {
            "p_shifts_pp": cfg["sensitivity"]["p_shifts_pp"],
            "area_scales": cfg["sensitivity"]["area_scales"],
            "critical_window_pp": cfg["intensity"]["critical_window_pp"],
        },
        "split": {
            "split_csv": cfg["split"]["split_csv"],
            "hard_check": "bypassed (subset/smoke, NOT OFFICIAL)" if _smoke_split
                          else "passed (684/160/156)",
        },
        "grade_splits": {s: {"n_patches": len(graded.get(s, [])),
                             "n_critical": sum(r["is_critical"] for r in graded.get(s, [])),
                             "transition_matrix": transition_matrices.get(s)}
                         for s in grade_splits},
        "split_roles": {"test": "official grading", "val": "reference only (NOT official)"},
        "known_anomalies": [
            {"id": aid, "split_in_csv": split_of_id.get(aid),
             "note": cfg["data"]["anomaly_notes"].get(aid, "")}
            for aid in sorted(cfg["data"].get("known_anomaly_ids", []))
        ],
        "area_conventions": {
            "truth": "A_new_true and A_study_true use the LABEL georef",
            "prediction": "A_new_pred and A_study_pred use the SAR georef",
            "narrow_pixel_note": "the 9 E-W-narrow-pixel labels are in TRAIN only; "
                                 "test/val grading is unaffected",
        },
        "locked_reference": LOCKED_REFERENCE,
    }
    utils.write_json(run_dir / "run_info.json", run_info)
    if not_official:
        common.write_not_official_txt(run_dir / "NOT_OFFICIAL.txt", not_official_reasons)

    log.info("run finished. artifacts in %s (not_official=%s)", run_dir, not_official)
    log.info("smoke/fallback numbers are NOT official - see NOT_OFFICIAL.txt / run_info.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Land-cover stratified FP/FN analysis of the exported concat-U-Net masks.

Post-processing only: reads labels + exported pred masks, samples the
land-cover proxy (WorldCover, or - smoke only - fixed-seed optical KMeans)
onto each patch's own grid, and reports per-class TP/FP/FN/TN and the area
contributions A(FP_s), A(FN_s), DeltaA_s = A(FP_s) - A(FN_s).

Never: re-trains, re-runs inference, re-selects the binarization threshold,
re-creates the split, or recomputes the locked official P1 numbers.

Usage:
    python run_landcover.py --config configs/smoke.yaml       # local smoke
    python run_landcover.py --config configs/full.yaml        # work computer
Overrides: --split-csv, --pred-masks-dir, --outputs-dir
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from landcover_fpfn import common, config as cfgmod, optical_proxy, report, stratify  # noqa: E402
from landcover_fpfn.worldcover import WorldCoverSet  # noqa: E402

# Locked official P1 comparison numbers (Res-verified, test set n=156, one
# official evaluation; quoted VERBATIM - this pipeline NEVER recomputes or
# replaces them, it only stratifies the exported masks).
LOCKED_REFERENCE = {
    "note": "locked official P1 numbers, quoted verbatim from the Res-verified "
            "official comparison (test set n=156, evaluated once). NOT recomputed "
            "by this pipeline; these remain authoritative.",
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


def _proxy_scheme(proxy_used: str, kmeans_cfg: dict) -> list[tuple[str, str, tuple[int, ...]]]:
    if proxy_used == "worldcover":
        return stratify.CLASSES
    k = int(kmeans_cfg["k"])
    return [
        (f"optcluster_{i}", f"光学聚类簇 {i}（聚类代理，非土地覆盖类）", (i,))
        for i in range(k)
    ]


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
    log = utils.setup_logging(run_dir / "run_log.txt", "landcover_fpfn")

    not_official_reasons: list[str] = []
    if cfg.get("smoke"):
        not_official_reasons.append("smoke: true")
    if cfg["split"].get("allow_subset"):
        not_official_reasons.append("split.allow_subset: true (684/160/156 check bypassed)")

    log.info("=== land-cover FP/FN stratification run ===")
    log.info("config: %s", args.config)
    log.info("run dir: %s", run_dir)

    # ---- split: load + hard check (never re-created) ----------------------
    split_of_id, _smoke_split = common.load_split_validated(cfg, log)
    split_ids = common.ids_for_splits(split_of_id, cfg["analysis"]["splits"])
    all_ids = sorted(i for ids in split_ids.values() for i in ids)

    # ---- dataset (labels / optical / SAR georef via the read-only package) --
    dataset = common.build_dataset(cfg, all_ids)

    # ---- prediction masks --------------------------------------------------
    def label_getter(pid):
        lab = dataset.read_label(pid)
        if lab is None:
            log.warning("label file missing for id %d (will be skipped in smoke mode)", pid)
        return lab

    masks: dict[int, dict[int, "object"]] = {}
    for split_name, ids in split_ids.items():
        try:
            masks[split_name] = common.resolve_pred_masks(
                cfg, split_name, ids, run_dir, smoke, label_getter)
        except SystemExit as e:
            log.error("%s", e)
            raise
        if cfg["pred_masks"]["source"] == "synthetic":
            not_official_reasons.append("pred_masks.source: synthetic (NOT model output)")
        if len(masks[split_name]) < len(ids):
            log.warning("split %s: pred masks available for %d/%d ids",
                        split_name, len(masks[split_name]), len(ids))

    # ---- land-cover proxy --------------------------------------------------
    proxy_used, wc_set = _resolve_proxy(cfg, smoke, run_dir, log, not_official_reasons)

    # ---- per-split stratification -----------------------------------------
    scheme = _proxy_scheme(proxy_used, cfg["proxy"]["kmeans"])
    skipped: list[dict] = []
    per_split_summary: dict[str, list[dict]] = {}
    per_split_patches: dict[str, list[dict]] = {}
    per_split_clusters: dict[str, list[dict]] = {}
    analyzed: dict[str, int] = {}

    for split_name, ids in split_ids.items():
        summary_rows: list[dict] = []
        patch_rows: list[dict] = []
        cluster_rows: list[dict] = []
        nodata_per_patch: dict[int, int] = {}
        n_ok = 0
        for pid in ids:
            label = dataset.read_label(pid)
            pred = masks[split_name].get(pid)
            if label is None or pred is None:
                reason = "label file missing" if label is None else "pred mask missing"
                skipped.append({"id": pid, "split": split_name, "reason": reason})
                if not smoke:
                    raise SystemExit(f"id {pid} ({split_name}): {reason} - refusing in full mode")
                continue
            g = dataset.read_georef(pid, cfg["analysis"]["grid"])
            row_areas = dataset.row_areas(pid, cfg["analysis"]["grid"])
            if g is None or not g.ok or row_areas is None:
                skipped.append({"id": pid, "split": split_name, "reason": "no usable georeferencing"})
                if not smoke:
                    raise SystemExit(f"id {pid} ({split_name}): no usable georeferencing")
                continue
            if proxy_used == "worldcover":
                wc_codes = wc_set.sample_patch(g)
                cls_map = stratify.map_worldcover_classes(wc_codes)
                nodata_per_patch[pid] = stratify.nodata_counts(cls_map)
            else:
                opt = dataset.read_optical(pid)
                if opt is None:
                    skipped.append({"id": pid, "split": split_name, "reason": "optical file missing (KMeans proxy needs it)"})
                    if not smoke:
                        raise SystemExit(f"id {pid} ({split_name}): optical file missing")
                    continue
                rgb = opt[:3].transpose(1, 2, 0)
                km = cfg["proxy"]["kmeans"]
                cls_map = optical_proxy.kmeans_labels(rgb, int(km["k"]), int(km["seed"]),
                                                      int(km["max_iter"]), int(km["n_init"]))
                nodata_per_patch[pid] = 0
                counts = [int((cls_map == i).sum()) for i in range(int(km["k"]))]
                row = {
                    "id": pid, "split": split_name,
                    "is_known_anomaly": 0, "anomaly_note": "",
                    "dominant_cluster": int(max(range(len(counts)), key=counts.__getitem__)),
                }
                for i, c in enumerate(counts):
                    row[f"cluster_{i}_pixels"] = c
                cluster_rows.append(row)
            is_anom, note = common.anomaly_flag(cfg, pid)
            if is_anom:
                log.info("anomaly id %d (%s): %s", pid, split_name, note or "(no note)")
            patch_rows.extend(stratify.stratify_patch(
                pid, split_name, is_anom, note, label, pred, cls_map, row_areas, scheme))
            n_ok += 1
        # re-order cluster rows for a stable schema
        if cluster_rows:
            first = cluster_rows[0]
            order = ["id", "split", "is_known_anomaly", "anomaly_note", "dominant_cluster"] + \
                    [f"cluster_{i}_pixels" for i in range(int(cfg["proxy"]["kmeans"]["k"]))]
            cluster_rows = [{k: r.get(k, "") for k in order} for r in cluster_rows]
        # fill per-patch anomaly flags into cluster rows too
        if cluster_rows:
            for r in cluster_rows:
                is_anom, note = common.anomaly_flag(cfg, r["id"])
                r["is_known_anomaly"] = int(is_anom)
                r["anomaly_note"] = note
        summary_rows = stratify.summarize_split(patch_rows, split_name, scheme)
        for r in summary_rows:
            r["nodata_pixels"] = sum(nodata_per_patch.values())
        analyzed[split_name] = n_ok
        per_split_summary[split_name] = summary_rows
        per_split_patches[split_name] = patch_rows
        per_split_clusters[split_name] = cluster_rows if proxy_used == "optical_kmeans" else None
        report.write_split_artifacts(run_dir, split_name, summary_rows, patch_rows,
                                     per_split_clusters[split_name], proxy_used)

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
            "synthetic_params": cfg["pred_masks"]["synthetic"] if cfg["pred_masks"]["source"] == "synthetic" else None,
        },
        "proxy": {
            "used": proxy_used,
            "worldcover_paths": list(cfg["worldcover"]["paths"]),
            "worldcover_tiles_loaded": [str(t.path) + f" ({t.backend})" for t in (wc_set.tiles if wc_set else [])],
            "kmeans_params": cfg["proxy"]["kmeans"] if proxy_used == "optical_kmeans" else None,
            "class_scheme": [{"class": k, "label": lbl, "codes": list(cs)} for k, lbl, cs in scheme],
        },
        "split": {
            "split_csv": cfg["split"]["split_csv"],
            "counts_in_csv": {s: len(split_ids[s]) for s in cfg["analysis"]["splits"]},
            "hard_check": "bypassed (subset/smoke, NOT OFFICIAL)" if _smoke_split else "passed (684/160/156)",
        },
        "analysis": {
            "splits": cfg["analysis"]["splits"],
            "split_roles": {"test": "official stratification", "val": "reference only (NOT official)"},
            "grid": cfg["analysis"]["grid"],
            "n_patches_analyzed": analyzed,
            "skipped": skipped,
        },
        "known_anomalies": [
            {"id": aid, "split_in_csv": split_of_id.get(aid), "note": cfg["data"]["anomaly_notes"].get(aid, "")}
            for aid in sorted(cfg["data"].get("known_anomaly_ids", []))
        ],
        "area_conventions": {
            "stratification_areas": "per-row pixel areas of the analysis grid's own georeferencing "
                                    "(~75 m2/px at ~29N, computed per file, never a hard-coded constant); "
                                    "one single grid per run - no mixing of two georefs in one area set",
            "narrow_pixel_note": "the 9 E-W-narrow-pixel labels are in TRAIN only; test/val stratification "
                                 "is unaffected",
        },
        "locked_reference": LOCKED_REFERENCE,
    }
    utils.write_json(run_dir / "run_info.json", run_info)
    if not_official:
        common.write_not_official_txt(run_dir / "NOT_OFFICIAL.txt", not_official_reasons)

    log.info("run finished. artifacts in %s (not_official=%s)", run_dir, not_official)
    log.info("smoke/fallback numbers are NOT official - see NOT_OFFICIAL.txt / run_info.json")
    return 0


def _resolve_proxy(cfg: dict, smoke: bool, run_dir: Path, log, not_official_reasons: list[str]):
    """Return (proxy_used, wc_set_or_None). Full-run WorldCover missing -> exit."""
    mode = cfg["proxy"]["mode"]
    wc_set = None
    wc_error: str | None = None
    if cfg["worldcover"]["paths"]:
        try:
            wc_set = WorldCoverSet(cfg["worldcover"], log)
            return "worldcover", wc_set
        except RuntimeError as e:
            wc_error = str(e)
    else:
        wc_error = "worldcover.paths is empty"

    if mode == "worldcover" or not smoke:
        raise SystemExit(
            "LAND-COVER PROXY MISSING (full run requires WorldCover)\n"
            f"  {wc_error}\n"
            "Prepare the ESA WorldCover 10 m regional crop on the work computer "
            "(see README.md, section 'WorldCover 裁剪准备') and put it under e.g.\n"
            "  D:/Grok_working_space/apmcm-26/layers/worldcover/\n"
            "then list that path in configs/full.yaml worldcover.paths and re-run.\n"
            "The optical-RGB KMeans fallback is allowed in SMOKE runs only."
        )
    log.warning("WorldCover unavailable (%s); SMOKE run: falling back to the "
                "fixed-seed optical-RGB KMeans clustering proxy (NOT a land-cover "
                "stratification)", wc_error)
    not_official_reasons.append("land-cover proxy fell back to optical-RGB KMeans clusters")
    return "optical_kmeans", None


if __name__ == "__main__":
    raise SystemExit(main())

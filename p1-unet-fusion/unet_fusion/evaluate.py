"""Evaluation of a trained U-Net on val/test with the baseline metric set.

Loads weights/best_val_iou.pt and tuning/selected_model.json from the run
dir, then for each requested split produces:

    eval/<split>/per_patch_metrics.csv    one row per patch (baseline columns
                                          + anomaly_note)
    eval/<split>/summary_metrics.csv      pooled/macro pixel metrics, area
                                          errors incl. mean_abs_rel_err (FORMAL),
                                          boundary F1
    eval/<split>/strata_metrics.csv       the same, stratified by the true
                                          flooded fraction
    eval/<split>/pred_masks/*.npy         optional (evaluate.save_pred_masks)

Area conversion uses each image's OWN georeferencing via georef.py - the
same code as the SAR baseline, so the numbers are directly comparable.
TEST is the official split and is meant to be evaluated exactly once.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from . import metrics, utils
from .georef import one_pixel_area_m2
from .models import forward_prob, make_model

log = logging.getLogger("unet_fusion")

PER_PATCH_FIELDS = [
    "id", "split", "is_known_anomaly", "anomaly_note", "center_lon", "center_lat",
    "label_sum", "pred_sum", "tp", "fp", "fn", "tn",
    "precision", "recall", "f1", "iou", "dice", "accuracy",
    "empty_agreement", "boundary_f1",
    "true_area_m2", "pred_area_m2", "one_px_area_m2",
    "err_m2", "abs_err_m2", "rel_err", "rel_denom_m2",
    "true_frac_pct", "stratum",
]

STRATA_FIELDS = [
    "split", "stratum", "n_patches", "mean_f1", "mean_iou",
    "mean_signed_err_m2", "mae_m2", "rmse_m2", "mean_rel_err", "mean_abs_rel_err",
    "total_true_km2", "total_pred_km2", "total_rel_err", "mean_boundary_f1",
]


def load_selected(run_dir: Path) -> tuple[dict, dict]:
    sel_path = run_dir / "tuning" / "selected_model.json"
    if not sel_path.exists():
        raise FileNotFoundError(
            f"{sel_path} not found: train first (python run_unet.py --config <cfg> train)."
        )
    with open(sel_path, "r", encoding="utf-8") as f:
        selected = json.load(f)
    ckpt_path = run_dir / "weights" / "best_val_iou.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} not found: train first.")
    return selected, {"path": ckpt_path}


def run_evaluation(cfg: dict, run_dir: Path, ds, ids: list[int],
                   split_map: dict[int, str], selected: dict) -> None:
    device = utils.pick_device(cfg, log)
    model, info = make_model(cfg)
    model = model.to(device)
    ckpt = torch.load(run_dir / "weights" / "best_val_iou.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    thr = float(selected["threshold"])
    log.info("evaluating %s (%d params) with threshold %.2f selected on VAL by %s",
             info["name"], info["n_parameters"], thr, selected.get("select_on"))

    anomaly_ids = set(int(x) for x in cfg["data"].get("known_anomaly_ids", []))
    anomaly_notes = {int(k): str(v) for k, v in cfg["data"].get("anomaly_notes", {}).items()}
    save_masks = bool(cfg["evaluate"].get("save_pred_masks", False))

    for split_name in cfg["evaluate"]["splits"]:
        split_ids = [i for i in ids if split_map.get(i) == split_name]
        if not split_ids:
            log.warning("eval split '%s' is empty - skipping", split_name)
            continue
        if split_name == "test":
            log.info("evaluating TEST once with the selected model (%d patches)", len(split_ids))
        else:
            log.warning("evaluating non-test split '%s' - reference only; "
                        "the official number is TEST", split_name)

        rows = []
        t0 = time.time()
        for i in split_ids:
            opt = ds.read_optical(i)
            sar = ds.read_sar(i)
            lab = ds.read_label(i)
            if opt is None or sar is None or lab is None:
                log.warning("id %d: input missing - skipped in eval", i)
                continue
            g_sar = ds.read_georef(i, "sar")
            g_lab = ds.read_georef(i, "label")
            if g_sar is None or g_lab is None:
                log.warning("id %d: georef missing - skipped in eval", i)
                continue
            prob = forward_prob(model, cfg, torch.from_numpy(np.ascontiguousarray(opt, dtype=np.float32)),
                                torch.from_numpy(np.ascontiguousarray(sar, dtype=np.float32)), device)
            prob = prob.numpy()
            mask = prob > thr
            lon, lat = g_sar.center_lon_lat()
            row = metrics.per_patch_row(
                pid=i, split_name=split_name, y=lab, pred=mask,
                g_sar=g_sar, g_lab=g_lab,
                one_px=one_pixel_area_m2(g_sar),
                is_anomaly=(i in anomaly_ids),
                center_lon=float(lon), center_lat=float(lat), cfg=cfg,
            )
            row["anomaly_note"] = anomaly_notes.get(i, "")
            rows.append(row)
            if save_masks:
                out_dir = run_dir / "eval" / split_name / "pred_masks"
                out_dir.mkdir(parents=True, exist_ok=True)
                np.save(out_dir / f"pred_{i}.npy", mask.astype(np.uint8))

        out_dir = run_dir / "eval" / split_name
        if rows:
            utils.write_csv(out_dir / "per_patch_metrics.csv", PER_PATCH_FIELDS, rows)
            summary, strata = metrics.summarize(rows, cfg, split_name)
            utils.write_csv(out_dir / "summary_metrics.csv",
                            ["section", "metric", "value", "unit"], summary)
            utils.write_csv(out_dir / "strata_metrics.csv", STRATA_FIELDS, strata)
            n_anom = sum(1 for r in rows if r["is_known_anomaly"])
            log.info("split %s: %d patches evaluated (%.1f s)%s",
                     split_name, len(rows), time.time() - t0,
                     f"; {n_anom} flagged known anomaly" if n_anom else "")
            _log_headline(summary, split_name)
        else:
            log.warning("no patches evaluated for split '%s'", split_name)


def _log_headline(summary: list[dict], split_name: str) -> None:
    d = {f"{r['section']}.{r['metric']}": r["value"] for r in summary}
    log.info("[%s] pooled P/R/F1/IoU: %s / %s / %s / %s | MAE %s m^2 | RMSE %s m^2 | "
             "mean_abs_rel_err %s | total_rel_err %s",
             split_name,
             d.get("pixel_pooled.precision"), d.get("pixel_pooled.recall"),
             d.get("pixel_pooled.f1"), d.get("pixel_pooled.iou"),
             d.get("area.mae_m2"), d.get("area.rmse_m2"),
             d.get("area.mean_abs_rel_err"), d.get("area.total_rel_err"))

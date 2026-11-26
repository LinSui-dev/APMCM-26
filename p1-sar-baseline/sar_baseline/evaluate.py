"""Pipeline orchestration: split -> tune -> evaluate, writing all CSVs.

Run-directory layout (under outputs/<run_name>_<timestamp>/):

    run_log.txt               full log
    run_info.json             config echo, counts, selected model, warnings
    split/
        spatial_split.csv     MAIN split (id, split, block_id, center)
        patch_meta.csv        georeferencing of every patch
        random_split.csv      optional optimistic upper-bound comparison
        split_notes.txt / random_split_notes.txt
    tuning/
        threshold_tuning_val.csv   every candidate scored on VAL
        selected_model.json        best candidate + its VAL metrics
    eval/<split_name>/
        per_patch_metrics.csv
        summary_metrics.csv
        strata_metrics.csv

Discipline: model parameters are fit on TRAIN only; thresholds/hyperparameters
are selected on VAL by IoU / area error (never accuracy); TEST is evaluated
exactly once, at the end. Smoke runs land in outputs/smoke/ and every artifact
is marked NOT official.
"""
from __future__ import annotations

import argparse
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import __version__
from . import io_data, metrics, models, split as splitmod, utils
from .georef import one_pixel_area_m2

log = logging.getLogger("sar_baseline")

NOT_OFFICIAL_BANNER = (
    "=" * 72 + "\n"
    "NOT OFFICIAL RESULTS\n"
    "This is a SMOKE run on a small subset of patches. The numbers below are\n"
    "for pipeline verification only and must NOT be used as formal results.\n"
    + "=" * 72
)


def resolve_run_dir(cfg: dict, args: argparse.Namespace) -> Path:
    base = Path(cfg["outputs"]["dir"])
    is_smoke = bool(cfg.get("smoke")) or (args.run_name and "smoke" in args.run_name.lower())
    if is_smoke:
        cfg["smoke"] = True
        run_dir = base / "smoke" / utils.now_ts()
    else:
        name = args.run_name or "run"
        run_dir = base / f"{name}_{utils.now_ts()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


class Pipeline:
    def __init__(self, cfg: dict, args: argparse.Namespace):
        self.cfg = cfg
        self.args = args
        self.run_dir = resolve_run_dir(cfg, args)
        self.smoke = bool(cfg.get("smoke"))
        utils.setup_logging(self.run_dir / "run_log.txt")
        if self.smoke:
            log.warning("\n%s", NOT_OFFICIAL_BANNER)
            utils.write_text(self.run_dir / "NOT_OFFICIAL.txt", NOT_OFFICIAL_BANNER + "\n")
            utils.write_text(Path(cfg["outputs"]["dir"]) / "smoke" / "NOT_OFFICIAL.txt",
                             NOT_OFFICIAL_BANNER + "\n")
        self.ds = io_data.Dataset(cfg)
        self.model = models.make_model(cfg)
        self.warnings: list[str] = []
        self.t0 = time.time()
        self.timings: dict[str, float] = {}
        log.info("run dir: %s", self.run_dir)
        log.info("sar source: %s", self.ds.sar_src)
        log.info("label source: %s", self.ds.label_src)
        log.info("model: %s   split: %s/%s   backend: %s",
                 cfg["model"]["name"], cfg["split"]["use"], cfg["split"]["method"],
                 cfg["data"]["backend"])

    # ------------------------------------------------------------------
    def _step_time(self, name: str) -> None:
        self.timings[name] = round(time.time() - self.t0, 1)
        log.info("step '%s' finished (%.1f s total)", name, self.timings[name])

    def _warn(self, msg: str) -> None:
        self.warnings.append(msg)
        log.warning("%s", msg)

    # ------------------------------------------------------------------
    def run(self) -> None:
        steps = set(self.args.steps)
        if "all" in steps:
            steps = {"split", "tune", "eval"}
        ids = self.ds.discover_ids()
        log.info("working with %d ids: %s ... %s", len(ids), ids[:5], ids[-5:])
        if self.smoke:
            log.warning("SMOKE RUN: results in %s are NOT official", self.run_dir)

        split_map = None
        if "split" in steps:
            split_map = self.do_split(ids)
        else:
            split_map = self._load_split(ids)
        self.split_map = split_map

        if "tune" in steps:
            self.do_tune(ids, split_map)
        if "eval" in steps:
            self.do_eval(ids, split_map)

        self.write_run_info(ids, split_map)
        log.info("done. outputs in %s", self.run_dir)

    # ------------------------------------------------------------------
    def do_split(self, ids: list[int]) -> dict[int, str]:
        cfg = self.cfg
        centers: dict[int, tuple[float, float]] = {}
        meta_rows: list[dict] = []
        missing: list[int] = []
        for i in ids:
            g = self.ds.read_georef(i, "sar")
            if g is None or not g.ok:
                missing.append(i)
                continue
            lon, lat = g.center_lon_lat()
            centers[i] = (float(lon), float(lat))
            meta_rows.append({
                "id": i,
                "center_lon": utils.fmt(lon, 8),
                "center_lat": utils.fmt(lat, 8),
                "width": g.width,
                "height": g.height,
                "dx": utils.fmt(g.dx, 10),
                "dy": utils.fmt(g.dy, 10),
                "crs": g.crs,
                "georef_source": g.source,
                "kind": g.kind,
            })
        if missing:
            self._warn(f"{len(missing)} ids have no usable georeferencing and were excluded "
                       f"from the split (first few: {missing[:5]})")
        use_ids = [i for i in ids if i in centers]

        if cfg["split"]["use"] == "spatial":
            split_of_id, blocks = splitmod.make_spatial_split(cfg, use_ids, centers)
        else:
            split_of_id, blocks = splitmod.make_random_split(cfg, use_ids)
            self._warn("using the RANDOM split - this is only an optimistic upper-bound "
                       "comparison, not the main result")

        out_dir = self.run_dir / "split"
        splitmod.write_split_csvs(out_dir, use_ids, split_of_id, blocks, centers, meta_rows, cfg)
        # also write to the shared location so a later `--steps tune,eval` can
        # reuse the split without re-running the split step
        shared = self._shared_split_dir()
        if shared != out_dir:
            splitmod.write_split_csvs(shared, use_ids, split_of_id, blocks, centers, meta_rows, cfg)
        log.info("split written to %s (shared copy: %s)", out_dir, shared)
        self._step_time("split")
        return split_of_id

    def _shared_split_dir(self) -> Path:
        base = Path(self.cfg["outputs"]["dir"])
        return (base / "smoke" / "split") if self.smoke else (base / "split")

    def _load_split(self, ids: list[int]) -> dict[int, str]:
        fname = f"{self.cfg['split']['use']}_split.csv"
        candidates = [self.run_dir / "split" / fname, self._shared_split_dir() / fname]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError(
                f"split file not found in {candidates[0]} or {candidates[1]}. "
                "Run with --steps split (or all) first."
            )
        log.info("loading split from %s", path)
        split_of_id = splitmod.load_split_csv(path)
        missing = [i for i in ids if i not in split_of_id]
        if missing:
            self._warn(f"{len(missing)} requested ids are missing from {path} "
                       f"(first few: {missing[:5]}); they will be skipped")
        return split_of_id

    # ------------------------------------------------------------------
    def do_tune(self, ids: list[int], split_map: dict[int, str]) -> None:
        train_ids = [i for i in ids if split_map.get(i) == "train"]
        val_ids = [i for i in ids if split_map.get(i) == "val"]
        if not train_ids or not val_ids:
            raise RuntimeError(
                f"tune needs non-empty train ({len(train_ids)}) and val ({len(val_ids)}) sets; "
                "use more patches or adjust split ratios/clusters"
            )
        log.info("tune: %d train, %d val ids", len(train_ids), len(val_ids))

        if isinstance(self.model, models.ThresholdModel):
            self._tune_threshold(train_ids, val_ids)
        else:
            self._fit_pixel_model(train_ids)
        self._step_time("tune")

    def _tune_threshold(self, train_ids: list[int], val_ids: list[int]) -> None:
        model: models.ThresholdModel = self.model
        hist = self.ds.accumulate_hist(train_ids)
        cands = model.threshold_candidates(hist)
        morphs = model.morph_options()
        if not cands:
            raise RuntimeError("no threshold candidates generated (check model.threshold.mode)")
        log.info("threshold tuning: %d candidates x %d morphology options on %d val patches",
                 len(cands), len(morphs), len(val_ids))

        # accumulators per (candidate, morph): tp,fp,fn,tn, err, abs, sq, rel, n, abs_rel
        acc: dict[tuple, list[float]] = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, 0.0])
        n_val = 0
        for i in val_ids:
            img = self.ds.read_sar(i)
            lab = self.ds.read_label(i)
            if img is None or lab is None:
                continue
            g_sar = self.ds.read_georef(i, "sar")
            g_lab = self.ds.read_georef(i, "label")
            areas_sar = self.ds.row_areas(i, "sar")
            areas_lab = self.ds.row_areas(i, "label")
            if g_sar is None or areas_sar is None:
                continue
            if g_lab is None or areas_lab is None:
                self._warn(f"id {i}: label georef missing; skipped in tuning")
                continue
            y = lab > 0
            true_area = float(y.sum(axis=1) @ areas_lab)
            one_px = one_pixel_area_m2(g_sar)
            masks = {c["name"]: model.apply_threshold(img, c) for c in cands}
            for c in cands:
                base = masks[c["name"]]
                for mname, mk in morphs:
                    p = models.apply_morph(base, mname, mk) if mname else base
                    tp, fp, fn, tn = metrics.confusion(y, p)
                    pred_area = float(p.sum(axis=1) @ areas_sar)
                    err = pred_area - true_area
                    a = acc[(c["name"], mname or "none")]
                    a[0] += tp; a[1] += fp; a[2] += fn; a[3] += tn
                    a[4] += err; a[5] += abs(err); a[6] += err * err
                    rel = err / max(true_area, one_px)
                    a[7] += rel; a[8] += 1; a[9] += abs(rel)
            n_val += 1
        if n_val == 0:
            raise RuntimeError("no val patches could be evaluated during tuning")

        rows = []
        for (cname, mname), a in acc.items():
            tp, fp, fn, tn = a[0], a[1], a[2], a[3]
            denom = tp + fp + fn
            pooled_iou = tp / denom if denom else 1.0
            macro_f1 = 0.0  # approximated by pooled here; per-patch macro also reported
            pos = tp + fn
            prec = tp / (tp + fp) if (tp + fp) else 1.0
            rec = tp / pos if pos else 1.0
            macro_f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            n = int(a[8])
            rows.append({
                "candidate": cname,
                "morph": mname,
                "val_n_patches": n,
                "val_pooled_iou": utils.fmt(pooled_iou, 6),
                "val_pooled_f1": utils.fmt(macro_f1, 6),
                "val_mean_signed_err_m2": utils.fmt(a[4] / n, 3),
                "val_mae_m2": utils.fmt(a[5] / n, 3),
                "val_rmse_m2": utils.fmt(np.sqrt(a[6] / n), 3),
                "val_mean_rel_err": utils.fmt(a[7] / n, 6),
                "val_mean_abs_rel_err": utils.fmt(a[9] / n, 6),
            })
        # selection criterion (never accuracy)
        crit = self.cfg["model"]["threshold"]["select_on"]
        best = None
        if crit == "area_mae":
            best = min(acc.items(), key=lambda kv: kv[1][5] / max(kv[1][8], 1))
        else:
            def score(kv):
                a = kv[1]
                d = a[0] + a[1] + a[2]
                iou = a[0] / d if d else 1.0
                if crit == "iou_macro":
                    pos = a[0] + a[2]
                    prec = a[0] / (a[0] + a[1]) if (a[0] + a[1]) else 1.0
                    rec = a[0] / pos if pos else 1.0
                    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
                    return f1
                return iou
            best = max(acc.items(), key=score)

        (bname, bmorph), ba = best
        cand = next(c for c in cands if c["name"] == bname)
        params = {
            "model": "threshold",
            "name": bname,
            "thr_type": cand["thr_type"],
            "value": float(cand["value"]),
            "morph": bmorph or "none",
        }
        tuning_dir = self.run_dir / "tuning"
        utils.write_csv(tuning_dir / "threshold_tuning_val.csv",
                        ["candidate", "morph", "val_n_patches", "val_pooled_iou",
                         "val_pooled_f1", "val_mean_signed_err_m2", "val_mae_m2",
                         "val_rmse_m2", "val_mean_rel_err",
                         "val_mean_abs_rel_err"], rows)
        sel_row = next(r for r in rows if r["candidate"] == bname and r["morph"] == (bmorph or "none"))
        utils.write_json(tuning_dir / "selected_model.json", {
            "params": params,
            "select_on": crit,
            "val_metrics": sel_row,
            "note": "selected on the VAL set; TEST is evaluated once afterwards",
        })
        self.selected_params = params
        log.info("selected %s + morph=%s (val %s = %s)",
                 bname, bmorph or "none", crit, sel_row.get("val_pooled_iou") if crit != "area_mae" else sel_row.get("val_mae_m2"))

    def _fit_pixel_model(self, train_ids: list[int]) -> None:
        model: models.PixelClassifierModel = self.model
        model.fit(self.ds, train_ids)
        params = {"model": model.kind, "scales": model.scales, "morph": model.morph}
        tuning_dir = self.run_dir / "tuning"
        utils.write_json(tuning_dir / "selected_model.json", {
            "params": params,
            "note": "pixel classifier fitted on TRAIN pixels only (subsampled, stratified); "
                    "no hyperparameter search in this baseline version",
        })
        self.selected_params = params

    # ------------------------------------------------------------------
    def do_eval(self, ids: list[int], split_map: dict[int, str]) -> None:
        cfg = self.cfg
        params = self._resolve_params(ids, split_map)
        splits = cfg["evaluate"]["splits"]
        anomaly_ids = set(int(x) for x in cfg["data"].get("known_anomaly_ids", []))
        pending_ids = set(int(x) for x in cfg["data"].get("pending_review_ids", []))
        for split_name in splits:
            split_ids = [i for i in ids if split_map.get(i) == split_name]
            if not split_ids:
                self._warn(f"eval split '{split_name}' is empty; skipping")
                continue
            if split_name == "test":
                log.info("evaluating TEST once with the selected model (%d patches)", len(split_ids))
            else:
                self._warn(f"evaluating non-test split '{split_name}' - "
                           "for debugging only; the paper number is TEST")
            rows = []
            for i in split_ids:
                img = self.ds.read_sar(i)
                lab = self.ds.read_label(i)
                if img is None or lab is None:
                    self._warn(f"id {i}: SAR or label missing; skipped in eval")
                    continue
                g_sar = self.ds.read_georef(i, "sar")
                g_lab = self.ds.read_georef(i, "label")
                if g_sar is None or g_lab is None:
                    self._warn(f"id {i}: georef missing; skipped in eval")
                    continue
                pred = self.model.predict(img, params)
                lon, lat = g_sar.center_lon_lat()
                row = metrics.per_patch_row(
                    pid=i, split_name=split_name, y=lab, pred=pred,
                    g_sar=g_sar, g_lab=g_lab,
                    one_px=one_pixel_area_m2(g_sar),
                    is_anomaly=(i in anomaly_ids),
                    is_pending_review=(i in pending_ids),
                    center_lon=float(lon), center_lat=float(lat), cfg=cfg,
                )
                rows.append(row)

            out_dir = self.run_dir / "eval" / split_name
            if rows:
                fieldnames = [
                    "id", "split", "is_known_anomaly", "is_pending_review",
                    "center_lon", "center_lat",
                    "label_sum", "pred_sum", "tp", "fp", "fn", "tn",
                    "precision", "recall", "f1", "iou", "dice", "accuracy",
                    "empty_agreement", "boundary_f1",
                    "true_area_m2", "pred_area_m2", "one_px_area_m2",
                    "err_m2", "abs_err_m2", "rel_err", "abs_rel_err", "rel_denom_m2",
                    "true_frac_pct", "stratum",
                ]
                utils.write_csv(out_dir / "per_patch_metrics.csv", fieldnames, rows)
                summary, strata = metrics.summarize(rows, cfg, split_name)
                utils.write_csv(out_dir / "summary_metrics.csv",
                                ["section", "metric", "value", "unit"], summary)
                utils.write_csv(out_dir / "strata_metrics.csv",
                                ["split", "stratum", "n_patches", "mean_f1", "mean_iou",
                                 "mean_signed_err_m2", "mae_m2", "rmse_m2",
                                 "mean_rel_err", "mean_abs_rel_err",
                                 "total_true_km2", "total_pred_km2", "total_rel_err",
                                 "mean_boundary_f1"], strata)
                n_anom = sum(1 for r in rows if r["is_known_anomaly"])
                n_pending = sum(1 for r in rows if r["is_pending_review"])
                if n_anom:
                    log.info("split %s: %d/%d patches are flagged known anomalies (%s)",
                             split_name, n_anom, len(rows), sorted(anomaly_ids))
                if n_pending:
                    log.info("split %s: %d/%d patches are pending review (%s)",
                             split_name, n_pending, len(rows), sorted(pending_ids))
            else:
                self._warn(f"no patches evaluated for split '{split_name}'")
        self._step_time("eval")

    def _resolve_params(self, ids: list[int], split_map: dict[int, str]) -> dict:
        cfg = self.cfg
        if isinstance(self.model, models.ThresholdModel) and self.model.mode == "val_tuned":
            path = self.run_dir / "tuning" / "selected_model.json"
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} not found: the val-tuned threshold model needs the tune step. "
                    "Run with --steps all (or tune,eval)."
                )
            import json
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)["params"]
        if isinstance(self.model, models.ThresholdModel):
            # fixed mode: derive params from the TRAIN histogram
            train_ids = [i for i in ids if split_map.get(i) == "train"]
            hist = self.ds.accumulate_hist(train_ids)
            cands = self.model.threshold_candidates(hist)
            c = cands[0]
            return {"model": "threshold", "name": c["name"], "thr_type": c["thr_type"],
                    "value": c["value"], "morph": "none"}
        if isinstance(self.model, models.PixelClassifierModel) and not self.model.fitted:
            log.warning("pixel model not fitted yet; fitting on TRAIN now")
            train_ids = [i for i in ids if split_map.get(i) == "train"]
            self.model.fit(self.ds, train_ids)
        return getattr(self, "selected_params", None) or {}

    # ------------------------------------------------------------------
    def write_run_info(self, ids: list[int], split_map: dict[int, str] | None) -> None:
        counts: dict[str, int] = defaultdict(int)
        if split_map:
            for i in ids:
                if i in split_map:
                    counts[split_map[i]] += 1
        georef_status: dict[str, int] = defaultdict(int)
        for i in ids:
            g = self.ds.read_georef(i, "sar")
            georef_status[g.source if g is not None else "missing"] += 1
        info = {
            "version": __version__,
            "smoke_run": self.smoke,
            "not_official": self.smoke,
            "timestamp": utils.now_ts(),
            "config": self.cfg,
            "ids": {"requested": len(ids), "first": ids[:5], "last": ids[-5:]},
            "split_counts": dict(counts),
            "georef_sources": dict(georef_status),
            "selected_params": getattr(self, "selected_params", None),
            "timings_sec": self.timings,
            "warnings": self.warnings,
            "label_audit": {
                "known_anomaly_ids": list(self.cfg["data"].get("known_anomaly_ids", [])),
                "known_anomaly_note": self.cfg["data"].get("known_anomaly_note"),
                "pending_review_ids": list(self.cfg["data"].get("pending_review_ids", [])),
                "pending_review_note": self.cfg["data"].get("pending_review_note"),
                "note": "flagged in audit only; not dropped from train; main convention unchanged",
            },
        }
        utils.write_json(self.run_dir / "run_info.json", info)

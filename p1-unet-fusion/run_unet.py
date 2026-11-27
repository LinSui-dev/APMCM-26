#!/usr/bin/env python3
"""CLI entry for the two P1 U-Net fusion pipelines (2026 APMCM Problem A).

Commands (Windows work computer, from the project root):

    # concat model: train (on train, threshold on val), then evaluate test once
    python run_unet.py all --config configs\\concat.yaml
    python run_unet.py train --config configs\\concat.yaml
    python run_unet.py evaluate --config configs\\concat.yaml

    # dual-branch model
    python run_unet.py all --config configs\\dual.yaml

    # comparison table (concat vs dual vs SAR threshold baseline)
    python run_unet.py compare --a concat --b dual

    # smoke run on a small subset (results are NOT official)
    python run_unet.py all --config configs\\smoke.yaml

The dataset split is loaded from the EXISTING spatial_split.csv
(684 train / 160 val / 156 test) and hard-checked at startup; it is never
re-created. Use --split-csv to point at a different CSV.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from unet_fusion import __version__, utils
from unet_fusion import config as cfgmod
from unet_fusion import compare, evaluate, io_data, split_io, train


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_unet.py",
        description="Two small U-Nets (concat / dual) for APMCM 2026 A-P1, reusing the SAR baseline split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    run_opts = argparse.ArgumentParser(add_help=False)
    run_opts.add_argument("--config", default=None,
                          help="YAML config (merged over code defaults; default configs/concat.yaml)")
    run_opts.add_argument("--run-name", default=None,
                          help="run folder name under outputs/ (default: model name)")
    run_opts.add_argument("--run-dir", default=None,
                          help="(evaluate only) use this existing run dir instead of the pointer")
    run_opts.add_argument("--split-csv", default=None,
                          help="override split.split_csv (the EXISTING spatial split)")
    run_opts.add_argument("--optical-source", default=None,
                          help="override data.optical_source (zip or dir; dirs may be a ';' list)")
    run_opts.add_argument("--sar-source", default=None, help="override data.sar_source")
    run_opts.add_argument("--label-source", default=None, help="override data.label_source")
    run_opts.add_argument("--sample-ids", default=None,
                          help="comma-separated ids, e.g. 1001,1500,2000 (overrides id range)")
    run_opts.add_argument("--max-samples", type=int, default=None,
                          help="cap the number of ids (sorted), for smoke runs")
    run_opts.add_argument("--cache-dir", default=None, help="override data.cache_dir")
    run_opts.add_argument("--backend", default=None, choices=["auto", "rasterio", "pil"],
                          help="georeferencing backend")
    run_opts.add_argument("--model-name", default=None, choices=["concat", "dual"],
                          help="override model.name")
    run_opts.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    run_opts.add_argument("--batch-size", type=int, default=None, help="override train.batch_size")
    run_opts.add_argument("--lr", type=float, default=None, help="override train.lr")
    run_opts.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"],
                          help="override train.device")
    run_opts.add_argument("--no-augment", action="store_true",
                          help="disable the h/v-flip + rot90 training augmentation")
    run_opts.add_argument("--eval-splits", default=None,
                          help="comma list of splits to evaluate, default from config (val,test)")
    run_opts.add_argument("--save-pred-masks", action="store_true",
                          help="write eval/<split>/pred_masks/pred_<id>.npy")

    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("all", parents=[run_opts], help="train + evaluate in one go",
                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub.add_parser("train", parents=[run_opts], help="train on train, tune threshold on val",
                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub.add_parser("evaluate", parents=[run_opts],
                   help="evaluate val/test with the saved weights + threshold",
                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    cp = sub.add_parser("compare", help="comparison table: two model run dirs (+ baseline CSV if readable)",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    cp.add_argument("--a", required=True,
                    help="first model: run dir path, or a run name resolved via outputs/<name>/last_run.txt")
    cp.add_argument("--b", required=True, help="second model, same resolution as --a")
    cp.add_argument("--baseline-csv", default=None,
                    help="override compare.baseline_summary_csv (SAR baseline summary)")
    cp.add_argument("--out", default=None,
                    help="output dir for the comparison (default outputs/compare_<ts>/")
    cp.add_argument("--config", default=None,
                    help="optional YAML config for compare defaults (outputs dir, baseline path)")
    return p.parse_args(argv)


def apply_overrides(cfg: dict, args: argparse.Namespace) -> None:
    d = cfg["data"]
    if args.optical_source:
        d["optical_source"] = args.optical_source
    if args.sar_source:
        d["sar_source"] = args.sar_source
    if args.label_source:
        d["label_source"] = args.label_source
    if args.sample_ids:
        d["sample_ids"] = [int(x.strip()) for x in args.sample_ids.split(",") if x.strip()]
    if args.max_samples is not None:
        d["max_samples"] = args.max_samples
    if args.cache_dir:
        d["cache_dir"] = args.cache_dir
    if args.backend:
        d["backend"] = args.backend
    if args.split_csv:
        cfg["split"]["split_csv"] = args.split_csv
    if args.model_name:
        cfg["model"]["name"] = args.model_name
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        cfg["train"]["lr"] = float(args.lr)
    if args.device:
        cfg["train"]["device"] = args.device
    if args.no_augment:
        cfg["train"]["augment"] = False
    if args.eval_splits:
        cfg["evaluate"]["splits"] = [x.strip() for x in args.eval_splits.split(",") if x.strip()]
    if getattr(args, "save_pred_masks", False):
        cfg["evaluate"]["save_pred_masks"] = True


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.command == "compare":
        cfg = cfgmod.load_config(args.config) if args.config else copy.deepcopy(cfgmod.DEFAULTS)
        return compare.run_compare(cfg, args)

    cfg = cfgmod.load_config(args.config or "configs/concat.yaml")
    apply_overrides(cfg, args)

    name = args.run_name or cfg["model"]["name"] or "run"
    smoke = bool(cfg.get("smoke")) or "smoke" in name.lower()
    if smoke:
        cfg["smoke"] = True
        name = "smoke"
    base = Path(cfg["outputs"]["dir"])
    pointer = base / name / "last_run.txt"

    if args.command in ("train", "all"):
        run_dir = (base / "smoke" if smoke else base / name) / utils.now_ts()
        run_dir.mkdir(parents=True, exist_ok=True)
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(run_dir.name, encoding="utf-8")
    else:  # evaluate
        if args.run_dir:
            run_dir = Path(args.run_dir)
        elif pointer.exists():
            run_dir = (base / "smoke" if smoke else base / name) / pointer.read_text(encoding="utf-8").strip()
        else:
            raise SystemExit(
                f"no run dir found for evaluate (looked for {pointer}). "
                "Train first, or pass --run-dir <existing run dir>."
            )
        if not run_dir.is_dir():
            raise SystemExit(f"run dir not found: {run_dir}")

    log = utils.setup_logging(run_dir / "run_log.txt")
    log.info("run_unet.py %s | command=%s | run dir: %s", __version__, args.command, run_dir)
    if smoke:
        log.warning("\n%s", utils.NOT_OFFICIAL_BANNER)
        utils.write_text(run_dir / "NOT_OFFICIAL.txt", utils.NOT_OFFICIAL_BANNER + "\n")
        utils.write_text(base / "smoke" / "NOT_OFFICIAL.txt", utils.NOT_OFFICIAL_BANNER + "\n")

    timings: dict[str, float] = {}
    t0 = time.time()

    # 1. ids requested by the config (before any data access, so that a bad
    #    split CSV fails FIRST, without touching the data sources)
    d = cfg["data"]
    if d.get("sample_ids"):
        req_ids = [int(x) for x in d["sample_ids"]]
    else:
        req_ids = list(range(int(d["id_min"]), int(d["id_max"]) + 1))
    if d.get("max_samples") is not None:
        req_ids = req_ids[: int(d["max_samples"])]

    # 2. split check - the split is loaded, never re-created
    split_csv = Path(cfg["split"]["split_csv"])
    if not split_csv.exists():
        raise SystemExit(
            f"split CSV not found: {split_csv}\n"
            "Point --split-csv at the EXISTING spatial_split.csv "
            "(e.g. D:/Grok_working_space/apmcm-26/p1-sar-baseline/outputs/"
            "run_20261126_180431/split/spatial_split.csv). This pipeline never re-creates the split."
        )
    split_of_id = split_io.load_split_csv(split_csv)
    missing = split_io.validate_split(cfg, split_of_id, req_ids, smoke, split_csv)
    req_ids = [i for i in req_ids if i not in missing]
    counts = Counter(split_of_id.values())
    utils.write_text(run_dir / "split" / "split_check.txt",
                     f"split CSV (loaded, NEVER re-created): {split_csv}\n"
                     f"counts in CSV: {dict(counts)}\n"
                     f"expected counts: {cfg['split']['expected_counts']}\n"
                     f"subset/smoke mode: {bool(smoke) or bool(cfg['split'].get('allow_subset', False))}\n"
                     f"anomaly ids in CSV: { {a: split_of_id.get(a) for a in cfg['data']['known_anomaly_ids']} }\n")
    log.info("split loaded from %s | counts: %s", split_csv, dict(counts))

    # 3. data sources, then the ids actually usable for this run
    ds = io_data.FusionDataset(cfg)
    ids = sorted(i for i in ds.discover_ids() if i in split_of_id and i in req_ids)
    log.info("working with %d ids: %s ... %s", len(ids), ids[:5], ids[-5:])
    timings["startup"] = round(time.time() - t0, 1)

    selected = None
    if args.command in ("train", "all"):
        t1 = time.time()
        selected = train.run_training(cfg, run_dir, ds, ids, split_of_id)
        timings["train"] = round(time.time() - t1, 1)
        log.info("training + threshold tuning finished (%.1f s)", timings["train"])

    if args.command in ("evaluate", "all"):
        if selected is None:
            selected, _ = evaluate.load_selected(run_dir)
        if selected.get("model") != cfg["model"]["name"]:
            log.warning("selected_model.json was trained for model '%s' but the config says '%s' "
                        "- use the same config file for train and evaluate",
                        selected.get("model"), cfg["model"]["name"])
        t1 = time.time()
        evaluate.run_evaluation(cfg, run_dir, ds, ids, split_of_id, selected)
        timings["evaluate"] = round(time.time() - t1, 1)

    utils.write_json(run_dir / "run_info.json", {
        "version": __version__,
        "smoke_run": smoke,
        "not_official": smoke,
        "timestamp": utils.now_ts(),
        "command": args.command,
        "config": cfg,
        "ids": {"requested": len(ids), "first": ids[:5], "last": ids[-5:]},
        "split_csv": str(split_csv),
        "split_counts": dict(counts),
        "anomaly_placement_from_csv": {str(a): split_of_id.get(a) for a in cfg["data"]["known_anomaly_ids"]},
        "selected_params": selected,
        "timings_sec": timings,
    })
    log.info("done. outputs in %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

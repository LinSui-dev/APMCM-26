#!/usr/bin/env python3
"""CLI entry for the P1 SAR single-source baseline (2026 APMCM Problem A).

CPU-only. Examples (Windows work computer):

    # full run with the default Windows data paths
    python run_baseline.py --config configs\\default.yaml

    # smoke run on 12 patches (NOT official results)
    python run_baseline.py --config configs\\default_smoke.yaml

    # explicit subset / directory instead of zip / random-split upper bound
    python run_baseline.py --sample-ids 1001,1500,2000
    python run_baseline.py --sar-source D:\\data\\sar_dir --label-source D:\\data\\lab_dir
    python run_baseline.py --split-use random
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sar_baseline import __version__
from sar_baseline import config as cfgmod
from sar_baseline import evaluate


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SAR single-source baseline for APMCM 2026 Problem A, Problem 1 (CPU-only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default="configs/default.yaml",
                   help="YAML config file (merged over code defaults)")
    p.add_argument("--steps", default="all",
                   help="comma list of split,tune,eval (or 'all')")
    p.add_argument("--run-name", default=None,
                   help="output folder prefix under outputs/ (timestamp is appended; "
                        "names containing 'smoke' mark the run as a smoke run)")
    p.add_argument("--sar-source", default=None,
                   help="override data.sar_source (inner zip path or extracted directory)")
    p.add_argument("--label-source", default=None,
                   help="override data.label_source")
    p.add_argument("--sample-ids", default=None,
                   help="comma-separated ids, e.g. 1001,1500,2000 (overrides id range)")
    p.add_argument("--max-samples", type=int, default=None,
                   help="cap the number of ids (sorted), for smoke runs")
    p.add_argument("--model", default=None, choices=["threshold", "pixel_lr", "pixel_rf"],
                   help="override model.name")
    p.add_argument("--split-use", default=None, choices=["spatial", "random"],
                   help="which split to use: spatial (main) or random (optimistic upper bound)")
    p.add_argument("--eval-splits", default=None,
                   help="comma list of splits to evaluate, default from config (test)")
    p.add_argument("--cache-dir", default=None,
                   help="override data.cache_dir (per-file disk cache)")
    p.add_argument("--backend", default=None, choices=["auto", "rasterio", "pil"],
                   help="georeferencing backend")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p.parse_args(argv)


def apply_overrides(cfg: dict, args: argparse.Namespace) -> None:
    d = cfg["data"]
    if args.sar_source:
        d["sar_source"] = args.sar_source
    if args.label_source:
        d["label_source"] = args.label_source
    if args.sample_ids:
        d["sample_ids"] = [int(x.strip()) for x in args.sample_ids.split(",") if x.strip()]
    if args.max_samples is not None:
        d["max_samples"] = args.max_samples
    if args.model:
        cfg["model"]["name"] = args.model
    if args.split_use:
        cfg["split"]["use"] = args.split_use
    if args.eval_splits:
        cfg["evaluate"]["splits"] = [x.strip() for x in args.eval_splits.split(",") if x.strip()]
    if args.cache_dir:
        d["cache_dir"] = args.cache_dir
    if args.backend:
        d["backend"] = args.backend
    args.steps = {x.strip() for x in args.steps.split(",") if x.strip()}
    if not args.steps:
        raise ValueError("--steps is empty")
    unknown = args.steps - {"split", "tune", "eval", "all"}
    if unknown:
        raise ValueError(f"unknown steps: {sorted(unknown)} (use split,tune,eval or all)")


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = cfgmod.load_config(args.config)
    apply_overrides(cfg, args)
    pipe = evaluate.Pipeline(cfg, args)
    pipe.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

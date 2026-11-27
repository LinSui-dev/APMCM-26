#!/usr/bin/env python3
"""Input-ablation driver for the P1 U-Net fusion model (2026 APMCM Problem A).

WHY: the headline P1 result (UNet-concat, pooled test IoU 0.849) compares a
*deep fused* model against a *single-source threshold* baseline, so it
confounds "deep network" with "extra modality".  This driver isolates the
contribution of each input source by feeding a constant-zero plane in place
of the ablated input -- the architecture, the split, the loss, the seeds and
the threshold-selection protocol are all untouched.

Modes (all keep the 5-channel concat input; only the CONTENT changes):
    sar_only : optical input fully zeroed      -> SAR (1 real ch) + zeros
    opt_only : SAR input zeroed                -> optical (4 real ch) + zero
    rgb3     : optical 4th channel zeroed      -> RGB (3 real ch) + SAR

Nothing inside p1-unet-fusion/ is modified; this script only subclasses its
FusionDataset and reuses its train/evaluate pipeline verbatim.  Outputs go to
this directory's outputs/<mode>/<timestamp>/.

Usage (from D:/Grok_working_space/apmcm-26/p1-unet-fusion):
    .venv/Scripts/python.exe ../p1-unet-ablations/ablate.py --mode sar_only
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FUSION_ROOT = HERE.parent / "p1-unet-fusion"
sys.path.insert(0, str(FUSION_ROOT))

import numpy as np  # noqa: E402

from unet_fusion import io_data  # noqa: E402

MODES = ("sar_only", "opt_only", "rgb3")
MODE = None  # set in main(); read by the patched dataset


class AblatedFusionDataset(io_data.FusionDataset):
    """FusionDataset whose ablated input is replaced by a constant-zero plane.

    The replacement happens at read time (after the on-disk cache), so the
    cache is shared with the full-model runs and nothing is re-decoded.
    """

    def read_optical(self, i: int):
        a = super().read_optical(i)
        if a is None:
            return None
        if MODE == "sar_only":
            return np.zeros_like(a)
        if MODE == "rgb3":
            b = a.copy()
            b[3, :, :] = 0
            return np.ascontiguousarray(b)
        return a

    def read_sar(self, i: int):
        a = super().read_sar(i)
        if a is None:
            return None
        if MODE == "opt_only":
            return np.zeros_like(a)
        return a


def main(argv=None) -> int:
    global MODE
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    MODE = args.mode

    import run_unet  # noqa: F401  (the teammate's CLI entry, used as a library)
    from unet_fusion import config as cfgmod

    # make every FusionDataset construction go through the ablated subclass
    io_data.FusionDataset = AblatedFusionDataset
    run_unet.io_data = io_data

    cfg = copy.deepcopy(cfgmod.load_config(str(FUSION_ROOT / "configs" / "concat.yaml")))
    cfg["outputs"]["dir"] = str(HERE / "outputs")
    # keeps a shared decode cache with the full-model runs (no re-decoding)
    os.environ.setdefault("ABLATION_MODE", args.mode)

    run_name = f"concat_{args.mode}"
    cli = ["all", "--config", str(FUSION_ROOT / "configs" / "concat.yaml"),
           "--run-name", run_name]
    if args.epochs is not None:
        cli += ["--epochs", str(args.epochs)]
    if args.device:
        cli += ["--device", args.device]

    # run_unet.main() reads its own config; load_config() is module-level, so
    # patch the loader so that only outputs.dir differs from the original run.
    orig_load = cfgmod.load_config

    def load_with_outputs(path=None):
        c = orig_load(path)
        c["outputs"]["dir"] = str(HERE / "outputs")
        if args.seed is not None:
            c["train"]["seed"] = int(args.seed)
        return c

    cfgmod.load_config = load_with_outputs
    print(f"[ablate] mode={args.mode} -> outputs under {HERE / 'outputs' / run_name}", flush=True)
    return run_unet.main(cli)


if __name__ == "__main__":
    raise SystemExit(main())

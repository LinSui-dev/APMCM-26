"""Compare candidate definitions of *new* inundation for the Hengzhou scene.

  M      model only            prob >= threshold
  D      dark only            GF-3-mapped DN < the P1 water threshold (80.758)
  C      change               dark after AND not dark before
  M&C    model AND change
  M&C&W  model AND change AND not pre-existing water   (the recommended product)
  C&W    change AND not pre-existing water

Usage:  python p3_definitions.py --date 20260716 [--sar-suffix _py] [--tag py]
Writes  derived/p3_definitions<tag>.csv  and  figures/fig_p3_definitions<tag>.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy import ndimage as ndi

P3 = Path(r"D:\Grok_working_space\apmcm-26\shared\p3")
DERIVED = P3 / "derived"
FIG = P3 / "figures"
THR_DN = 80.7581534870624      # P1 global-threshold baseline, same DN scale
PIX_KM2 = 1e-4                 # 100 m2 = 1e-4 km2
SEL = Path(r"D:\Grok_working_space\apmcm-26\p1-unet-fusion\outputs\concat"
           r"\20261126_235633\tuning\selected_model.json")


def clean(m, min_px=25):
    m = ndi.binary_closing(m, np.ones((3, 3)))
    m = ndi.binary_opening(m, np.ones((3, 3)))
    lab, n = ndi.label(m)
    if n:
        sz = np.bincount(lab.ravel())
        keep = np.where(sz >= min_px)[0]
        m = np.isin(lab, keep[keep > 0])
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20260716")
    ap.add_argument("--pre", default="20260627")
    ap.add_argument("--sar-suffix", default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    date = args.date

    with rasterio.open(DERIVED / f"prob_{date}{args.sar_suffix}.tif") as d:
        prob = d.read(1)
    with rasterio.open(DERIVED / f"GF3like8bit_{date}_VV{args.sar_suffix}.tif") as d:
        post = d.read(1)
    with rasterio.open(DERIVED / f"GF3like8bit_{args.pre}_VV{args.sar_suffix}.tif") as d:
        pre_sar = d.read(1)
    with rasterio.open(DERIVED / "preflood_water.tif") as d:
        prew = d.read(1)
    thr = float(json.loads(SEL.read_text(encoding="utf-8"))["threshold"])

    valid = (prob >= 0) & (prew != 255) & (post > 0)
    W = prew == 1
    M = clean((prob >= thr) & valid)
    D = clean((post < THR_DN) & valid)
    C = clean((post < THR_DN) & (pre_sar >= THR_DN) & valid)
    masks = {"M": M, "D": D, "C": C, "M&C": M & C,
             "M&C&W": M & C & ~W, "C&W": C & ~W}
    rows = []
    for k, m in masks.items():
        lab, n = ndi.label(m)
        sz = np.bincount(lab.ravel())[1:] if n else np.array([0])
        row = dict(definition=k, area_km2=round(float(m.sum() * PIX_KM2), 3),
                   frac_of_valid=round(float(m.sum() / max(valid.sum(), 1)), 5),
                   frac_of_land=round(float(m.sum() / max((valid & ~W).sum(), 1)), 5),
                   n_components=int(n),
                   median_component_px=int(np.median(sz)) if n else 0,
                   p90_component_px=int(np.percentile(sz, 90)) if n else 0)
        rows.append(row)
        print(row)
    dst = DERIVED / f"p3_definitions{args.tag}.csv"
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", dst)

    f = 8
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    sar = post[::f, ::f]
    for a, (k, m) in zip(ax.ravel(), masks.items()):
        v = m[::f, ::f]
        a.imshow(sar, cmap="gray", interpolation="nearest", vmin=0, vmax=200)
        a.imshow(np.ma.masked_where(~v, v), cmap="autumn", interpolation="nearest",
                 vmin=0, vmax=1, alpha=0.85)
        a.set_title(f"{k}: {m.sum() * PIX_KM2:.1f} km2", fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"New-inundation definitions, Hengzhou {date}"
                 f"{' (' + args.sar_suffix.strip('_') + ' alignment)' if args.sar_suffix else ''}"
                 " - background: S1 VV, GF-3-like DN", fontsize=11)
    fig.tight_layout()
    out = FIG / f"fig_p3_definitions{args.tag}.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

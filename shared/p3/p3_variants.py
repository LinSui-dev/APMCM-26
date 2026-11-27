"""Exploratory: does hysteresis thresholding turn the transfer mask into coherent
inundation polygons without changing its area much?

  M_hyst   prob >= hi as seeds, grown into prob >= lo
  C_ml     post-flood minus pre-flood backscatter (3x3 multi-look) <= -3 dB
  F        M_hyst & C_ml & ~pre-existing water, opened with a 5x5 disk and
           filtered to components >= 50 px (0.5 ha)

Usage: python p3_variants.py [--hi 0.55] [--lo 0.30] [--dthr -3]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy import ndimage as ndi

P3 = Path(r"D:\Grok_working_space\apmcm-26\shared\p3")
DERIVED, FIG = P3 / "derived", P3 / "figures"
PIX_KM2 = 1e-4


def clean(m, min_px=25, disk=1):
    if disk > 1:
        y, x = np.ogrid[-disk:disk + 1, -disk:disk + 1]
        se = (x * x + y * y) <= disk * disk
    else:
        se = np.ones((3, 3), bool)
    m = ndi.binary_closing(m, se)
    m = ndi.binary_opening(m, se)
    lab, n = ndi.label(m)
    if n:
        sz = np.bincount(lab.ravel())
        keep = np.where(sz >= min_px)[0]
        m = np.isin(lab, keep[keep > 0])
    return m


def hysteresis(p, hi, lo):
    core = p >= hi
    lab, n = ndi.label(p >= lo)
    if n == 0:
        return core
    keep = np.unique(lab[core])
    keep = keep[keep > 0]
    return np.isin(lab, keep)


def ml_db(date, win=3):
    with rasterio.open(P3 / "s1_rtc" / date / f"VV_{date}_10m_dB.tif") as s:
        db = s.read(1)
    pw = ndi.uniform_filter(np.power(10.0, db / 10.0), size=win)
    return 10.0 * np.log10(np.maximum(pw, 1e-10))


def rd(p):
    with rasterio.open(p) as d:
        return d.read(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hi", type=float, default=0.55)
    ap.add_argument("--lo", type=float, default=0.30)
    ap.add_argument("--dthr", type=float, default=-3.0)
    args = ap.parse_args()

    pre_w = rd(DERIVED / "preflood_water.tif")
    W = pre_w == 1
    valid = pre_w != 255
    d = ml_db("20260716") - ml_db("20260627")
    C = clean((d <= args.dthr) & valid, 25)

    out = {}
    for tag, suf in (("pooled", ""), ("py", "_py")):
        p = rd(DERIVED / f"prob_20260716{suf}.tif")
        out[f"M_hyst_{tag}"] = hysteresis(p, args.hi, args.lo) & valid
        out[f"F_{tag}"] = clean(out[f"M_hyst_{tag}"] & C & ~W, 50, disk=2)

    rows = [dict(variant=k, area_km2=round(float(v.sum() * PIX_KM2), 3),
                 frac_of_valid=round(float(v.mean()), 5))
            for k, v in out.items()]
    rows.append(dict(variant="C_ml", area_km2=round(float(C.sum() * PIX_KM2), 3),
                     frac_of_valid=round(float(C.mean()), 5)))
    for r in rows:
        print(r)
    with open(DERIVED / "p3_variants.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["variant", "area_km2", "frac_of_valid"])
        w.writeheader()
        w.writerows(rows)

    keys = ["M_hyst_pooled", "M_hyst_py", "C_ml", "F_pooled", "F_py"]
    f = 8
    with rasterio.open(DERIVED / "GF3like8bit_20260716_VV_py.tif") as s:
        bg = s.read(1)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for a, k in zip(ax.ravel(), keys):
        v = out.get(k, C)[::f, ::f]
        a.imshow(bg[::f, ::f], cmap="gray", vmin=0, vmax=200, interpolation="nearest")
        a.imshow(np.ma.masked_where(~v, v), cmap="autumn", vmin=0, vmax=1, alpha=0.85,
                 interpolation="nearest")
        nm = out.get(k, C).sum() * PIX_KM2
        a.set_title(f"{k}: {nm:.1f} km2", fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    ax.ravel()[-1].axis("off")
    fig.suptitle(f"Hysteresis ({args.hi:.2f}/{args.lo:.2f}) and multi-look change "
                 f"({args.dthr:+.0f} dB) variants, Hengzhou 2026-07-16", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig_p3_variants.png", dpi=140)
    print("wrote", FIG / "fig_p3_variants.png")


if __name__ == "__main__":
    main()

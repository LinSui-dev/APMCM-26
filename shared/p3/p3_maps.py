"""Problem 3 figures: study area, pre/post imagery and the new-inundation overlay."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

P3 = Path(r"D:\Grok_working_space\apmcm-26\shared\p3")
DERIVED = P3 / "derived"
FIG = P3 / "figures"


def stretch(a: np.ndarray, lo=2, hi=98) -> np.ndarray:
    v = a[a > 0]
    if v.size < 10:
        return np.zeros_like(a, dtype="float32")
    p1, p2 = np.percentile(v, [lo, hi])
    if p2 <= p1:
        p2 = p1 + 1
    return np.clip((a.astype("float32") - p1) / (p2 - p1), 0, 1)


def read_ds(path: Path, factor: int, bands=None):
    with rasterio.open(path) as ds:
        idx = bands or 1
        a = ds.read(idx)
        tr = ds.transform
    if factor > 1:
        a = a[:, ::factor, ::factor] if a.ndim == 3 else a[::factor, ::factor]
    return a, tr


def extent_km(tr, shape, factor):
    h, w = shape
    x0, y0 = tr.c, tr.f + tr.e * h * factor
    return [0, w * factor * tr.a / 1000.0, 0, h * factor * abs(tr.e) / 1000.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20260716")
    ap.add_argument("--factor", type=int, default=6)
    ap.add_argument("--zoom", default="", help="row,col,size in fine pixels: row0,col0,n")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    f = args.factor

    with rasterio.open(DERIVED / "optical_pre_32649_10m.tif") as ds:
        rgb = ds.read([3, 2, 1])          # B04, B03, B02 in the mosaic's band order
        tr = ds.transform
        H, W = ds.height, ds.width
    with rasterio.open(DERIVED / f"GF3like8bit_{args.date}_VV.tif") as ds:
        sar = ds.read(1)
    with rasterio.open(DERIVED / f"newflood_{args.date}.tif") as ds:
        new = ds.read(1)
    valid = (new != 255)

    win = None
    if args.zoom:
        r0, c0, n = (int(x) for x in args.zoom.split(","))
        win = (slice(r0, r0 + n), slice(c0, c0 + n))

    def crop(a):
        return a[..., win[0], win[1]] if win else a[..., ::f, ::f]

    rgb_w = crop(rgb)
    sar_w = crop(sar)
    new_w = crop(new)
    val_w = crop(valid)

    comp = np.zeros((rgb_w.shape[1], rgb_w.shape[2], 3), dtype="float32")
    for i in range(3):
        comp[..., i] = stretch(rgb_w[i])
    comp[~val_w] = 0.15
    sar_img = stretch(sar_w)
    sar_img[~val_w] = 0.15
    ov = comp.copy()
    m = (new_w == 1)
    ov[m] = 0.35 * ov[m] + np.array([0.75, 0.05, 0.05], dtype="float32")

    step = (f if not win else 1) * 10 / 1000.0
    ext = [0, rgb_w.shape[2] * step, 0, rgb_w.shape[1] * step]
    fig, ax = plt.subplots(1, 3, figsize=(16, 7.2))
    for a, img, title in zip(ax, (comp, np.dstack([sar_img] * 3), ov),
                             ("Pre-disaster optical (S2, R/G/B)", "Post-disaster SAR (S1, VV)",
                              f"New inundation, {args.date}")):
        a.imshow(img, extent=ext, interpolation="nearest")
        a.set_title(title, fontsize=11)
        a.set_xlabel("km"); a.set_ylabel("km")
    frac = 100.0 * float(new_w.sum()) / max(float(val_w.sum()), 1)
    fig.suptitle(f"Hengzhou study area - new inundation {args.date}: "
                 f"{frac:.2f}% of the analysed area", fontsize=12)
    fig.tight_layout()
    out = FIG / f"fig_p3_overview_{args.date}.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()

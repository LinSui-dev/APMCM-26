"""How much of the 'new inundation' survives stronger spatial averaging?

Compares the multi-look kernel size used for the change detection: a flood
signal at field scale should survive 7x7 - 15x15 averaging while speckle does
not.  Prints area / connectivity for each kernel and threshold.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage as ndi

ROOT = Path(r"D:\Grok_working_space\apmcm-26")
S1 = ROOT / "shared/p3/s1_rtc"
OUT = ROOT / "shared/p3/derived"
PX_KM2 = 1e-4


def read(date: str) -> np.ndarray:
    with rasterio.open(S1 / date / f"VV_{date}_10m_dB.tif") as ds:
        return ds.read(1)


def box(a: np.ndarray, k: int) -> np.ndarray:
    """nan-aware mean over a k x k window, done in linear power."""
    p = np.where(np.isfinite(a), 10 ** (a / 10.0), np.nan)
    v = np.isfinite(p).astype("float32")
    p0 = np.where(np.isfinite(p), p, 0.0)
    ker = np.ones((k, k), dtype="float32")
    num = ndi.convolve(p0, ker, mode="nearest")
    den = ndi.convolve(v, ker, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        m = num / den
    return 10 * np.log10(m)


def report(name: str, mask: np.ndarray) -> None:
    lab, n = ndi.label(mask)
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        biggest = sizes.max() * PX_KM2
        n1ha = int((sizes * PX_KM2 >= 0.01).sum())
        n25 = int((sizes * PX_KM2 >= 0.25).sum())
    else:
        biggest = n1ha = n25 = 0
    print(f"{name:26s} area {mask.sum()*PX_KM2:8.2f} km2 | comps {n:6d} | "
          f">=0.01 km2 {n1ha:5d} | >=0.25 km2 {n25:4d} | largest {biggest:6.2f} km2")


def main() -> None:
    pre, post = read("20260627"), read("20260716")
    for k in (3, 7, 11, 15, 21):
        d = box(post, k) - box(pre, k)
        for thr in (-3.0, -2.5, -2.0):
            report(f"k={k:2d} thr={thr}", (d <= thr) & np.isfinite(d))
        print()


if __name__ == "__main__":
    main()

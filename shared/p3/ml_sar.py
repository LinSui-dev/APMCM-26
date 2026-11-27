"""Multilooked variant of the GF-3-like 8-bit SAR, for evaluating the speckle sensitivity
of the Hengzhou transfer.

Sentinel-1 GRD is single-look in azimuth and ~4-look in range, while the GF-3 training
patches were delivered already multi-looked.  Averaging N x N pixels in *linear power*
before the histogram match reduces speckle by a factor sqrt(N) and makes the input texture
closer to the training distribution.  The LUT itself is the one calibrated on 2026-06-27
(see analysis/gf3_s1_mapping.py) so the temporal signal between dates is preserved.

Usage:  python ml_sar.py [--windows 3 5]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage as ndi

sys.path.insert(0, r"D:\Grok_working_space\apmcm-26\analysis")
import gf3_s1_mapping as gm  # noqa: E402

P3 = Path(r"D:\Grok_working_space\apmcm-26\shared\p3")
S1 = P3 / "s1_rtc"
DERIVED = P3 / "derived"
DATES = ["20260627", "20260704", "20260716"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", nargs="+", type=int, default=[3, 5])
    ap.add_argument("--ref", default="20260627")
    ap.add_argument("--ref-cdf", default="",
                    help="path to a 256-bin GF-3 DN histogram to match onto "
                         "(default: the pooled 1000-patch histogram)")
    args = ap.parse_args()

    ref = gm.gf3_reference_cdf()
    if args.ref_cdf:
        h = np.load(args.ref_cdf).astype("float64")
        ref = np.cumsum(h) / h.sum()
    cdf_ref, _ = gm.scene_db_cdf(str(S1 / args.ref / f"VV_{args.ref}_10m_dB.tif"))
    lut = gm.build_lut(cdf_ref, ref)

    db_min, db_max, db_step = gm.DB_GRID[0], gm.DB_GRID[-1], gm.DB_GRID[1] - gm.DB_GRID[0]

    def to_dn(db: np.ndarray) -> np.ndarray:
        idx = np.clip(((db - db_min) / db_step).round().astype("int64"), 0, len(lut) - 1)
        return lut[idx].astype("uint8")

    for win in args.windows:
        for d in DATES:
            src = S1 / d / f"VV_{d}_10m_dB.tif"
            dst = DERIVED / (f"GF3like8bit_{d}_VV_ml{win}.tif" if not args.ref_cdf
                             else f"GF3like8bit_{d}_VV_py.tif")
            if dst.exists():
                print("exists", dst.name)
                continue
            with rasterio.open(src) as s:
                db = s.read(1)
                prof = s.profile.copy()
            pw = np.power(10.0, db / 10.0)
            pw = ndi.uniform_filter(pw, size=win)
            db_ml = 10.0 * np.log10(np.maximum(pw, 1e-10))
            prof.update(count=1, dtype="uint8", nodata=255, compress="deflate")
            with rasterio.open(dst, "w", **prof) as o:
                o.write(to_dn(db_ml), 1)
                o.set_band_description(1, f"GF-3-like 8-bit DN, {win}x{win} multilook")
            v = to_dn(db_ml)
            print(f"{dst.name}: DN p1/p50/p99 = "
                  f"{np.percentile(v, [1, 50, 99]).round(0).tolist()}, mean {v.mean():.1f}")


if __name__ == "__main__":
    main()

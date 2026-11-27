"""Quantile mapping between the 8-bit GF-3 HH imagery of the competition dataset and
Sentinel-1 RTC VV backscatter (dB).

The P1/P2 models were trained on the 8-bit GF-3 HH patches shipped with the problem.
Applying them to Sentinel-1 requires putting the new scene into the *same* radiometric
space, otherwise the learned threshold/UNet response is meaningless.  Two operations are
provided:

  db_to_dn   histogram matching: the scene's own dB cumulative distribution is mapped onto
             the reference (GF-3) cumulative distribution, so the mapped image has the
             statistics the network was trained on.
  dn_to_db   the inverse, for reporting backscatter-equivalent values and for sanity checks.

Both directions are monotone by construction (cumulative maxima enforce monotonicity), so
relative ordering of pixels — and therefore the location of the water/land boundary — is
preserved.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import rasterio

ROOT = r"D:\Grok_working_space\apmcm-26"
ANALYSIS = os.path.join(ROOT, "analysis")
DERIVED = os.path.join(ROOT, "shared", "p3", "derived")
HIST = os.path.join(ANALYSIS, "gf3_hist_all1000.npy")
EDGES = np.arange(-35.0, 10.001, 0.01, dtype="float64")
DB_GRID = 0.5 * (EDGES[:-1] + EDGES[1:])  # bin centres, one value per CDF entry


def gf3_reference_cdf() -> np.ndarray:
    h = np.load(HIST).astype("float64")
    return np.cumsum(h / h.sum())


def scene_db_cdf(path: str) -> tuple[np.ndarray, int]:
    with rasterio.open(path) as ds:
        a = ds.read(1)
    v = a[np.isfinite(a)]
    v = np.clip(v, EDGES[0], EDGES[-1])
    hist, _ = np.histogram(v, bins=EDGES)
    cdf = np.cumsum(hist) / hist.sum()
    return cdf, v.size


def build_lut(cdf_src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """dB grid -> 8-bit DN, via double CDF."""
    q = cdf_src
    dn = np.interp(q, ref, np.arange(256, dtype="float64"))
    dn = np.maximum.accumulate(np.clip(dn, 0, 255))
    return dn


def main() -> None:
    ref = gf3_reference_cdf()
    os.makedirs(DERIVED, exist_ok=True)
    per_scene = "--per-scene" in os.sys.argv
    scenes = sorted({d for d in os.listdir(os.path.join(ROOT, "shared", "p3", "s1_rtc"))
                     if d.isdigit()})
    # A SINGLE lookup table is calibrated on the pre-flood baseline scene and then applied
    # to every date.  Per-scene matching would force all dates onto the same histogram and
    # therefore erase exactly the darkening signal that indicates new open water; it is
    # kept behind --per-scene only as a negative control.
    ref_date = "20260627"
    ref_src = os.path.join(ROOT, "shared", "p3", "s1_rtc", ref_date,
                           f"VV_{ref_date}_10m_dB.tif")
    if not os.path.exists(ref_src):
        raise SystemExit(f"missing calibration scene {ref_src}")
    cdf_ref, n_ref = scene_db_cdf(ref_src)
    lut_fixed = build_lut(cdf_ref, ref)
    print(f"LUT calibrated on {ref_date} (pre-flood baseline), "
          f"{n_ref} px; per_scene={per_scene}")
    rows = []
    luts = {}
    for date in scenes:
        src = os.path.join(ROOT, "shared", "p3", "s1_rtc", date, f"VV_{date}_10m_dB.tif")
        if not os.path.exists(src):
            print(f"{date}: missing, skip")
            continue
        cdf_src, n = scene_db_cdf(src)
        lut = build_lut(cdf_src, ref) if per_scene else lut_fixed
        luts[date] = lut
        def dn_at(q: float, cdf=cdf_src, lut=lut) -> float:
            db = float(np.interp(q, cdf, DB_GRID))
            return float(np.interp(db, DB_GRID, lut))
        rows.append(dict(date=date, sensor="S1 RTC VV", pixels=n,
                         lut=("per-scene" if per_scene else f"fixed ({ref_date})"),
                         ref="GF-3 HH 8-bit pooled CDF (1000 patches)",
                         db_p01=float(np.interp(0.01, cdf_src, DB_GRID)),
                         db_p50=float(np.interp(0.50, cdf_src, DB_GRID)),
                         db_p99=float(np.interp(0.99, cdf_src, DB_GRID)),
                         dn_p01=dn_at(0.01), dn_p50=dn_at(0.50), dn_p90=dn_at(0.90),
                         dn_p95=dn_at(0.95), dn_p99=dn_at(0.99),
                         dn_mean=float(np.interp(DB_GRID, DB_GRID, lut).dot(
                             np.diff(np.r_[0.0, cdf_src])))))
        print(f"{date}: dB p1/p50/p99 = {rows[-1]['db_p01']:.1f}/{rows[-1]['db_p50']:.1f}/"
              f"{rows[-1]['db_p99']:.1f}  ->  DN p1/p50/p90/p95 = {rows[-1]['dn_p01']:.0f}/"
              f"{rows[-1]['dn_p50']:.0f}/{rows[-1]['dn_p90']:.0f}/{rows[-1]['dn_p95']:.0f}")
        # materialise the mapped 8-bit image
        with rasterio.open(src) as ds:
            a = ds.read(1)
            prof = ds.profile.copy()
        idx = np.clip(((np.nan_to_num(a, nan=DB_GRID[0]) - DB_GRID[0]) /
                       (DB_GRID[1] - DB_GRID[0])).round().astype("int64"), 0, len(lut) - 1)
        mapped = lut[idx].astype("uint8")
        prof.update(dtype="uint8", nodata=0, compress="deflate", predictor=2)
        dst = os.path.join(DERIVED, f"GF3like8bit_{date}_VV.tif")
        with rasterio.open(dst, "w", **prof) as out:
            out.write(mapped, 1)
            out.set_band_description(1, "GF-3-like 8-bit DN (histogram-matched)")
        print(f"  wrote {os.path.basename(dst)}  mean {mapped.mean():.1f} ")

    # reverse table for the record: GF-3 DN -> representative dB, using the median scene
    tab = []
    if luts:
        date = sorted(luts)[0]
        for dn in range(0, 256, 5):
            q = ref[dn]
            db = float(np.interp(q, luts[date], DB_GRID))
            tab.append(dict(gf3_dn=dn, cdf=float(q), approx_s1_vv_db=db,
                            pct_saturated_at_255=float((ref >= 0.999).sum())))
    pd.DataFrame(tab).to_csv(os.path.join(DERIVED, "gf3_dn_to_s1_db.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(DERIVED, "s1_quantile_mapping_summary.csv"), index=False)
    with open(os.path.join(DERIVED, "quantile_mapping.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(method="per-scene CDF matching of S1 RTC VV (dB) onto the pooled "
                              "GF-3 HH 8-bit CDF of the 1000 training patches",
                       db_grid=[float(DB_GRID[0]), float(DB_GRID[-1]), float(DB_GRID[1] - DB_GRID[0])],
                       scenes=rows,
                       caveat="HH (GF-3) vs VV (S1) polarisation and incidence-angle "
                              "differences are not corrected; the mapping is radiometric only."),
                  fh, indent=2, ensure_ascii=False)
    print("done")


if __name__ == "__main__":
    main()

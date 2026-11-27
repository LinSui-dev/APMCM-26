"""Threshold sensitivity for the official P3 new-inundation product.

Uses the SAME cleaning pipeline as the repaired p3_final.py:
  3x3 multilook in linear power;
  (post - pre) <= threshold;
  not pre-event optical water (and valid);
  binary closing then opening with a disk of radius 2 (5x5);
  MMU 0.25 ha (25 pixels);
  drop any pre-event water grown back by closing;
  re-apply MMU only (no second close/open);
  Official AOI is the full existing raster (no latitude cut, no township clip).

Does NOT run the exploratory p3_smooth_test.py kernel sweep, and does not
write a 15-39 km2 smoothness interval.

Usage:
  D:\\anaconda3\\envs\\py313\\python.exe p3_threshold_sensitivity.py

Outputs
  shared/p3/derived/p3_threshold_sensitivity.csv
  shared/p3/derived/p3_threshold_sensitivity.json
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage as ndi

P3 = Path(r"D:\Grok_working_space\apmcm-26\shared\p3")
DERIVED = P3 / "derived"
PIX_KM2 = 1e-4
PRE = "20260627"
DATE = "20260716"
MMU_PX = 25
THRESHOLDS = (-2.5, -3.0, -3.5)


def rd(p):
    with rasterio.open(p) as d:
        return d.read(1)


def ml_db(date, win=3):
    with rasterio.open(P3 / "s1_rtc" / date / f"VV_{date}_10m_dB.tif") as s:
        db = s.read(1)
    pw = ndi.uniform_filter(np.power(10.0, db / 10.0), size=win)
    return 10.0 * np.log10(np.maximum(pw, 1e-10))


def clean(m, min_px=MMU_PX, disk=2):
    y, x = np.ogrid[-disk:disk + 1, -disk:disk + 1]
    se = (x * x + y * y) <= disk * disk
    m = ndi.binary_closing(m, se)
    m = ndi.binary_opening(m, se)
    lab, n = ndi.label(m)
    if n:
        sz = np.bincount(lab.ravel())
        keep = np.where(sz >= min_px)[0]
        m = np.isin(lab, keep[keep > 0])
    return m


def remmu(m, min_px=MMU_PX):
    lab, n = ndi.label(m)
    if not n:
        return m
    sz = np.bincount(lab.ravel())
    keep = np.where(sz >= min_px)[0]
    return np.isin(lab, keep[keep > 0])


def official_new(delta, valid, W, thr):
    """Headline product definition, pre-flood water already subtracted."""
    return remmu(clean((delta <= thr) & valid & ~W) & ~W)


def change_including_preflood(delta, valid, thr):
    """Same morphology and MMU, but pre-flood water is NOT subtracted.

    This column exists so the two quantities are never mixed into one interval.
    It is not the official new-inundation area.
    """
    return remmu(clean((delta <= thr) & valid))


def main() -> None:
    pre_w = rd(DERIVED / "preflood_water.tif")
    valid = pre_w != 255
    W = (pre_w == 1) & valid
    delta = ml_db(DATE) - ml_db(PRE)

    rows = []
    for thr in THRESHOLDS:
        new = official_new(delta, valid, W, thr)
        raw = change_including_preflood(delta, valid, thr)
        row = dict(
            date=DATE,
            dthr_db=thr,
            new_inundation_km2=round(float(new.sum() * PIX_KM2), 3),
            change_including_preflood_km2=round(float(raw.sum() * PIX_KM2), 3),
            new_fraction_of_aoi=round(float(new.sum() / max(valid.sum(), 1)), 5),
            aoi_km2=round(float(valid.sum() * PIX_KM2), 3),
        )
        rows.append(row)
        print(row)

    pipeline = dict(
        multi_look=3,
        morphology="binary closing then opening, disk radius 2 (5x5)",
        min_mapping_unit_ha=0.25,
        post_morphology_preflood_removal=True,
        latitude_cut=False,
        township_polygon_clip=False,
        aoi="full existing 10 m raster",
        note=("new_inundation_km2 is the official definition (pre-flood water "
              "removed before and after morphology). "
              "change_including_preflood_km2 uses the same morphology but keeps "
              "pre-flood water; do not combine the two into one interval. "
              "No smoothness-window interval is reported here."),
    )
    with open(DERIVED / "p3_threshold_sensitivity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (DERIVED / "p3_threshold_sensitivity.json").write_text(
        json.dumps({"pipeline": pipeline, "rows": rows}, indent=2), encoding="utf-8")
    print("wrote", DERIVED / "p3_threshold_sensitivity.csv")


if __name__ == "__main__":
    main()

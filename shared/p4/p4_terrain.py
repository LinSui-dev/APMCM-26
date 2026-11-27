"""P4 terrain layer: elevation and slope of the inundated surface versus the dry area."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform

ROOT = Path(r"D:\Grok_working_space\apmcm-26")
DEM = ROOT / "shared/p4/dem/Copernicus_DSM_COG_10_N22_00_E109_00_DEM.tif"
FLOOD = ROOT / "shared/p3/derived/newflood_final_20260716.tif"
PRE = ROOT / "shared/p3/derived/preflood_water.tif"
OUT = ROOT / "shared/p4/derived"


def main() -> None:
    with rasterio.open(FLOOD) as f:
        fl = f.read(1)
        mask_valid = fl != 255
        new = fl == 1
        prof = f.profile.copy()
        crs, tr, shape = f.crs, f.transform, f.shape
    with rasterio.open(PRE) as p:
        pre = p.read(1) == 1

    with rasterio.open(DEM) as d:
        vrt = WarpedVRT(d, crs=crs, transform=tr, width=shape[1], height=shape[0],
                        resampling=Resampling.bilinear, nodata=np.nan)
        z = vrt.read(1).astype("float32")
    z = np.where(z > -1000, z, np.nan)

    # slope in degrees from the projected 10 m grid
    gy, gx = np.gradient(np.nan_to_num(z, nan=0.0), 10.0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope[~np.isfinite(z)] = np.nan

    def stats(m):
        zz, ss = z[m], slope[m]
        return {
            "cells": int(m.sum()),
            "z_median": float(np.nanmedian(zz)),
            "z_p10": float(np.nanpercentile(zz, 10)),
            "z_p90": float(np.nanpercentile(zz, 90)),
            "slope_median": float(np.nanmedian(ss)),
        }

    dry = mask_valid & ~new & ~pre
    rows = {
        "new_inundation": stats(mask_valid & new),
        "pre_event_water": stats(mask_valid & pre),
        "dry_land": stats(dry),
    }

    # hypsometric exposure: how the inundated area is distributed by elevation band
    edges = np.arange(0, 320 + 1, 10, dtype=float)
    tot = np.zeros(len(edges) - 1)
    flood = np.zeros(len(edges) - 1)
    for i in range(len(edges) - 1):
        band = mask_valid & (z >= edges[i]) & (z < edges[i + 1])
        tot[i] = band.sum()
        flood[i] = (band & new).sum()
    with open(OUT / "p4_hypsometry.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["z_low_m", "z_high_m", "area_km2", "inundated_km2", "inundated_share"])
        for i in range(len(edges) - 1):
            w.writerow([edges[i], edges[i + 1], round(tot[i] * 1e-4, 3),
                        round(flood[i] * 1e-4, 3),
                        round(flood[i] / tot[i], 5) if tot[i] else 0])

    # share of the inundated area below a set of elevations
    zf = z[mask_valid & new]
    cum = {f"share_below_{int(e)}m": float((zf < e).mean()) for e in (20, 30, 40, 50, 60, 80, 100)}

    res = {
        "note": "Copernicus DEM GLO-30 resampled bilinearly to the 10 m UTM49N flood grid",
        "units": "metres above EGM2008 geoid, slope in degrees",
        **rows,
        "inundation_elevation": cum,
        "median_elevation_gap_m": rows["new_inundation"]["z_median"] - rows["dry_land"]["z_median"],
    }
    (OUT / "p4_terrain.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

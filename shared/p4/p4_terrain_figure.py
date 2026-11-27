"""P4 terrain figure: hypsometry of the inundated area and slope contrast with dry land."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

ROOT = Path(r"D:\Grok_working_space\apmcm-26")
DEM = ROOT / "shared/p4/dem/Copernicus_DSM_COG_10_N22_00_E109_00_DEM.tif"
FLOOD = ROOT / "shared/p3/derived/newflood_final_20260716.tif"
PRE = ROOT / "shared/p3/derived/preflood_water.tif"
OUT = ROOT / "shared/p4/figures"


def main() -> None:
    with rasterio.open(FLOOD) as f:
        fl = f.read(1)
        valid = fl != 255
        new = fl == 1
        crs, tr, shp = f.crs, f.transform, f.shape
    with rasterio.open(PRE) as p:
        pre = p.read(1) == 1
    with rasterio.open(DEM) as d:
        vrt = WarpedVRT(d, crs=crs, transform=tr, width=shp[1], height=shp[0],
                        resampling=Resampling.bilinear, nodata=np.nan)
        z = vrt.read(1).astype("float32")
    z = np.where(z > -1000, z, np.nan)
    gy, gx = np.gradient(np.nan_to_num(z, nan=0.0), 10.0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope[~np.isfinite(z)] = np.nan

    rows = list(csv.DictReader(open(ROOT / "shared/p4/derived/p4_hypsometry.csv", encoding="utf-8")))
    lo = np.array([float(r["z_low_m"]) for r in rows])
    area = np.array([float(r["area_km2"]) for r in rows])
    fla = np.array([float(r["inundated_km2"]) for r in rows])
    share = np.where(area > 0, fla / np.maximum(area, 1e-9) * 100, 0)

    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.2))
    keep = area > 1.0
    ax[0].bar(lo[keep], fla[keep], width=9, color="#c0392b", label="inundated area")
    ax[0].set_xlabel("elevation (m)")
    ax[0].set_ylabel("inundated area per 10 m band (km²)")
    ax[0].set_title("(a) Hypsometry of the study area", fontsize=9.5)
    ax[0].legend(fontsize=7.5, frameon=False)
    axb = ax[0].twinx()
    axb.plot(lo[keep] + 4.5, share[keep], "o-", color="#1f4e79", ms=3.5, lw=1.2)
    axb.set_ylabel("share of the class inundated (%)", color="#1f4e79", fontsize=8)
    axb.tick_params(axis="y", labelcolor="#1f4e79", labelsize=7.5)
    axb.set_ylim(0, max(6, share[keep].max() * 1.25))

    bins = np.arange(0, 30, 0.5)
    dry = valid & ~new & ~pre
    ax[1].hist(np.clip(slope[dry], 0, 29.9), bins=bins, density=True, color="#95a5a6",
               alpha=0.75, label="dry land")
    ax[1].hist(np.clip(slope[new], 0, 29.9), bins=bins, density=True, color="#c0392b",
               alpha=0.65, label="new inundation")
    ax[1].set_xlabel("terrain slope (degrees)")
    ax[1].set_ylabel("density")
    ax[1].set_title("(b) Slope distribution: inundated vs dry", fontsize=9.5)
    ax[1].legend(fontsize=7.5, frameon=False)
    ax[1].set_xlim(0, 20)

    fig.suptitle("Terrain control on the 2026-07-16 inundation (Copernicus GLO-30 DEM)",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_p4_terrain.png", dpi=150)
    print("wrote", OUT / "fig_p4_terrain.png")


if __name__ == "__main__":
    main()

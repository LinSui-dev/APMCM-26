"""Build a 10 m mask of pixels north of the declared 22.90°N study-area bound.

Exclusion is by latitude, not township polygons. GADM 4.1 China stops at
county level and must not be used to clip the study area.

A pixel is excluded iff its centre latitude (EPSG:4326) is strictly greater
than 22.90°N. The underlying 10 m raster is not cropped; those pixels are
dropped from `valid` and from all official totals.

Usage:
  D:/anaconda3/envs/py313/python.exe p3_build_exclusion_mask.py

Outputs (shared/p3/derived)
  exclude_north_of_22p90.tif   uint8, 1=north of bound, 0=keep, 255=outside current AOI
  exclude_north_of_22p90.json  counts, residual pre-flood pixels, raster corners
  p3_raster_extent.json        pixel-corner lon/lat of the full 10 m raster
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

ROOT = Path(r"D:\Grok_working_space\apmcm-26")
PRE = ROOT / "shared/p3/derived/preflood_water.tif"
FLOOD16 = ROOT / "shared/p3/derived/newflood_final_20260716.tif"
OUT = ROOT / "shared/p3/derived"
NORTH_LAT = 22.90
PIX_KM2 = 1e-4


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(PRE) as ds:
        pre = ds.read(1)
        tr, crs, H, W, b, prof = ds.transform, ds.crs, ds.height, ds.width, ds.bounds, ds.profile
        rows, cols = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        xs, ys = rasterio.transform.xy(tr, rows, cols, offset="center")
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        lons, lats = warp_transform(crs, "EPSG:4326", xs.reshape(-1), ys.reshape(-1))
        lats = np.asarray(lats, dtype=np.float64).reshape(H, W)

    valid = pre != 255
    north = lats > NORTH_LAT
    xs_c = [b.left, b.right, b.right, b.left]
    ys_c = [b.bottom, b.bottom, b.top, b.top]
    clons, clats = warp_transform(crs, "EPSG:4326", xs_c, ys_c)
    extent = dict(
        crs=str(crs), width=int(W), height=int(H), pixel_m=10.0,
        utm_left=float(b.left), utm_bottom=float(b.bottom),
        utm_right=float(b.right), utm_top=float(b.top),
        lon_min=round(float(min(clons)), 6), lon_max=round(float(max(clons)), 6),
        lat_min=round(float(min(clats)), 6), lat_max=round(float(max(clats)), 6),
    )
    (OUT / "p3_raster_extent.json").write_text(json.dumps(extent, indent=2), encoding="utf-8")
    print("full raster pixel-corner extent EPSG:4326:", extent)

    residual = None
    flood16 = None
    n_new = None
    if FLOOD16.exists():
        with rasterio.open(FLOOD16) as ds:
            flood16 = ds.read(1)
        residual = int(((flood16 == 1) & (pre == 1)).sum())
        n_new = int(((north & (flood16 == 1)).sum()))
        print(f"current 16 July mask residual pre-flood-water pixels: {residual} "
              f"({residual * PIX_KM2:.3f} km2)")

    n_in = int(north.sum())
    n_valid = int((north & valid).sum())
    n_pre = int((north & (pre == 1)).sum())
    print(f"pixels with centre lat > {NORTH_LAT:.2f}: {n_in} total, "
          f"{n_valid} in current AOI ({n_valid * PIX_KM2:.3f} km2); "
          f"current new inundation north of bound: "
          f"{'n/a' if n_new is None else round(n_new * PIX_KM2, 4)} km2; "
          f"pre-flood water north of bound: {n_pre * PIX_KM2:.3f} km2")

    out = np.where(valid, np.where(north, np.uint8(1), np.uint8(0)), np.uint8(255))
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8",
                crs=crs, transform=tr, nodata=255, compress="deflate")
    dst = OUT / "exclude_north_of_22p90.tif"
    with rasterio.open(dst, "w", **prof) as o:
        o.write(out, 1)
        o.set_band_description(1, "1=centre lat > 22.90N, 0=keep, 255=outside AOI")

    report = dict(
        method="latitude",
        north_bound_lat=NORTH_LAT,
        rule="drop pixels whose centre latitude is strictly greater than 22.90 N",
        not_township_polygons=True,
        gadm_not_used=True,
        exclusion_pixels=n_in,
        exclusion_valid_km2=round(n_valid * PIX_KM2, 4),
        current_new_inundation_north_of_bound_km2=None if n_new is None else round(n_new * PIX_KM2, 4),
        current_preflood_water_north_of_bound_km2=round(n_pre * PIX_KM2, 4),
        residual_preflood_pixels_on_current_july16_mask=residual,
        residual_preflood_km2=None if residual is None else round(residual * PIX_KM2, 4),
        raster_extent=extent,
        analysis_lat_max=NORTH_LAT,
        note=("Paper should state that Yunbiao/Wuli are kept out by this declared "
              "latitude bound, not by township polygons. Wuli Zhen (Qintang, Guigang) "
              "has its seat north of the raster. Do not clip with county-level GADM."),
    )
    (OUT / "exclude_north_of_22p90.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", dst)
    print("wrote", OUT / "exclude_north_of_22p90.json")


if __name__ == "__main__":
    main()

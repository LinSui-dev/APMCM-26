"""P4 - 1 km exposure grid for the Hengzhou flood (2026-07-16).

Joins the P3 new-inundation mask with population (WorldPop 2020 1 km UNadj),
land cover (ESA WorldCover 2021 10 m) and the OSM road network, aggregated on a
1 km grid in EPSG:32649.

Outputs
  shared/p4/derived/p4_grid_1km_20260716.csv
  shared/p4/derived/p4_summary_20260716.json
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform

ROOT = Path(r"D:\Grok_working_space\apmcm-26")
P3 = ROOT / "shared/p3/derived"
FLOOD = P3 / "newflood_final_20260716.tif"
PREWATER = P3 / "preflood_water.tif"
POP = ROOT / "shared/p4/worldpop/chn_ppp_2020_1km_Aggregated_UNadj.tif"
LC = ROOT / "shared/p4/worldcover/ESA_WorldCover_10m_2021_v200_N21E108_Map.tif"
OUT = ROOT / "shared/p4/derived"
BLOCK = 100          # 100 x 10 m = 1 km
PX_M2 = 100.0

LC_NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "cropland", 50: "builtup",
            60: "bare", 70: "snow", 80: "water", 90: "wetland", 95: "mangrove",
            100: "moss"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(FLOOD) as f:
        flood = f.read(1)
        tr, crs, H, W = f.transform, f.crs, f.height, f.width
        bounds = f.bounds
    pre = rasterio.open(PREWATER).read(1)
    valid = flood != 255
    new = flood == 1
    print(f"grid {H}x{W}  valid {valid.sum()*PX_M2/1e6:.1f} km2  new {new.sum()*PX_M2/1e6:.2f} km2")

    # ---- land cover on the same 10 m grid ------------------------------------
    with rasterio.open(LC) as src, WarpedVRT(src, crs=crs, transform=tr, width=W, height=H,
                                           resampling=Resampling.nearest) as vrt:
        lc = vrt.read(1)
    print("land cover classes:", {int(k): int(v) for k, v in
                                  zip(*np.unique(lc[valid], return_counts=True))})

    # ---- population per 10 m pixel ------------------------------------------
    with rasterio.open(POP) as src:
        px_area = abs(src.transform.a * src.transform.e) * 111320.0 * 111320.0 * 0.0 + 0.0
        # persons per source cell -> persons per m2 (source cell ~0.008333 deg square)
        cell_h_m = abs(src.transform.e) * 111320.0
        cell_w_m = abs(src.transform.a) * 111320.0 * np.cos(np.deg2rad(22.7))
        cell_m2 = cell_h_m * cell_w_m
        with WarpedVRT(src, crs=crs, transform=tr, width=W, height=H,
                       resampling=Resampling.average, src_nodata=src.nodata,
                       nodata=0.0) as vrt:
            dens = vrt.read(1).astype("float64")     # persons per source cell, averaged
    pop10 = np.clip(dens, 0, None) / cell_m2 * PX_M2      # persons per 10 m pixel
    print(f"population in AOI: {pop10[valid].sum():,.0f} (source cell {cell_h_m:.0f}x{cell_w_m:.0f} m)")

    # ---- roads on the same grid ---------------------------------------------
    import shapefile
    road_px = np.zeros((H, W), dtype=bool)
    osm = ROOT / "shared/p4/osm/guangxi/gis_osm_roads_free_1.shp"
    shp = shapefile.Reader(str(osm), encoding="utf-8", encodingErrors="replace")
    geoms = []
    for i in range(shp.numRecords):
        try:
            sh = shp.shape(i)
        except Exception:
            continue
        pts = sh.points
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if max(xs) < 108.95 or min(xs) > 109.60:
            continue
        if max(ys) < 22.40 or min(ys) > 22.95:
            continue
        parts = list(sh.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            if b - a < 2:
                continue
            seg = pts[a:b]
            x, y = warp_transform("EPSG:4326", crs,
                                  [p[0] for p in seg], [p[1] for p in seg])
            geoms.append(({"type": "LineString", "coordinates": list(zip(x, y))}, 1))
    road_px = rasterize(geoms, out_shape=(H, W), transform=tr, fill=0, default_value=1,
                        dtype="uint8", all_touched=True).astype(bool)
    print(f"roads rasterised: {len(geoms)} segments, {road_px.sum()*10/1000:.1f} km")

    # ---- aggregate to 1 km blocks, including remainder edge strips ----------
    # Previous H//BLOCK, W//BLOCK truncation dropped a 10-px bottom strip and a
    # 49-px right strip, so the 2,850 cells summed to ~2,849.98 km2 instead of
    # the study-area raster (~2,882.96 km2).  Edge blocks may be smaller than
    # 1 km; their centroids use the actual slice centre.
    row_starts = list(range(0, H, BLOCK))
    col_starts = list(range(0, W, BLOCK))
    nr, nc = len(row_starts), len(col_starts)

    def blk(a):
        out = np.zeros((nr, nc), dtype=np.float64)
        for i, r0 in enumerate(row_starts):
            r1 = min(r0 + BLOCK, H)
            for j, c0 in enumerate(col_starts):
                c1 = min(c0 + BLOCK, W)
                out[i, j] = a[r0:r1, c0:c1].sum()
        return out

    valid_b = blk(valid.astype(np.float64))
    new_b = blk(new.astype(np.float64))
    pre_b = blk((pre == 1).astype(np.float64))
    pop_b = blk(pop10.astype(np.float64))
    popx_b = blk((pop10 * new).astype(np.float64))
    road_b = blk(road_px.astype(np.float64))
    roadx_b = blk((road_px & new).astype(np.float64))
    lc_b = {k: blk((lc == k).astype(np.float64)) for k in LC_NAMES}

    rows = []
    for r in range(nr):
        r0 = row_starts[r]
        r1 = min(r0 + BLOCK, H)
        for c in range(nc):
            if valid_b[r, c] <= 0:
                continue
            c0 = col_starts[c]
            c1 = min(c0 + BLOCK, W)
            x = tr.c + ((c0 + c1) / 2) * tr.a
            y = tr.f + ((r0 + r1) / 2) * tr.e
            lon, lat = warp_transform(crs, "EPSG:4326", [x], [y])
            row = dict(row=r, col=c, lon=round(lon[0], 5), lat=round(lat[0], 5),
                       area_km2=round(float(valid_b[r, c]) * PX_M2 / 1e6, 4),
                       new_km2=round(float(new_b[r, c]) * PX_M2 / 1e6, 4),
                       pre_water_km2=round(float(pre_b[r, c]) * PX_M2 / 1e6, 4),
                       pop=round(float(pop_b[r, c]), 1),
                       pop_exposed=round(float(popx_b[r, c]), 1),
                       road_km=round(float(road_b[r, c]) * 10 / 1000, 3),
                       road_flooded_km=round(float(roadx_b[r, c]) * 10 / 1000, 3))
            for k, nm in LC_NAMES.items():
                row[f"lc_{nm}_km2"] = round(float(lc_b[k][r, c]) * PX_M2 / 1e6, 4)
            rows.append(row)

    fields = list(rows[0].keys())
    with open(OUT / "p4_grid_1km_20260716.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # ---- summary -------------------------------------------------------------
    n_new = float(new.sum())
    pop_aoi = float(pop10[valid].sum())
    pop_exp = float((pop10 * new).sum())
    grid_area = float(sum(r["area_km2"] for r in rows))
    grid_pop_exp = float(sum(r["pop_exposed"] for r in rows))
    tot = dict(
        aoi_km2=round(float(valid.sum()) * PX_M2 / 1e6, 3),
        new_inundation_km2=round(n_new * PX_M2 / 1e6, 3),
        population_aoi=round(pop_aoi, 0),
        population_exposed=round(pop_exp, 0),
        population_in_new_ratio=round(pop_exp / max(pop_aoi, 1), 4),
        road_km_total=round(float(road_px.sum()) * 10 / 1000, 1),
        road_km_flooded=round(float((road_px & new).sum()) * 10 / 1000, 1),
        cells=int(len(rows)),
        cells_with_flood=int((new_b > 0).sum()),
        grid_area_km2=round(grid_area, 3),
        grid_population_exposed=round(grid_pop_exp, 1),
        population_source="WorldPop 2020 UN-adjusted, 1 km aggregated (chn_ppp_2020_1km_Aggregated_UNadj.tif)",
        population_method=(
            "Source cell counts were warped (average) onto the 10 m flood grid and "
            "converted to persons per 10 m pixel using the source cell area at 22.7 N. "
            "Official population and exposure are sums over every valid 10 m pixel of "
            "the study-area raster (flood != 255), with no latitude cut and no township-polygon clip. The 1 km grid includes remainder edge blocks "
            "so its pop_exposed and area sums match the 10 m totals (within rounding)."
        ),
    )
    print(f"grid vs 10 m check: area {grid_area:.3f} vs {tot['aoi_km2']}, "
          f"exposed {grid_pop_exp:.1f} vs {pop_exp:.1f}")
    for k, nm in LC_NAMES.items():
        m = lc == k
        tot[f"lc_{nm}_km2"] = round(float((m & valid).sum()) * PX_M2 / 1e6, 2)
        tot[f"lc_{nm}_flooded_km2"] = round(float((m & new).sum()) * PX_M2 / 1e6, 3)
        tot[f"lc_{nm}_flooded_share"] = (
            round(float((m & new).sum()) / max(float((m & valid).sum()), 1), 4))
    pop_lc = {}
    for k, nm in LC_NAMES.items():
        m = lc == k
        pop_lc[nm] = round(float((pop10 * (m & new)).sum()), 0)
    tot["population_exposed_by_landcover"] = pop_lc

    (OUT / "p4_summary_20260716.json").write_text(json.dumps(tot, indent=2), encoding="utf-8")
    print(json.dumps(tot, indent=2))
    print("wrote", OUT / "p4_grid_1km_20260716.csv")


if __name__ == "__main__":
    main()

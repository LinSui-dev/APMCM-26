"""P4 - OSM exposure of the P3 inundation: roads, buildings, health facilities.

Reads the Geofabrik Guangxi free shapefiles, keeps the features inside the P3 AOI,
reprojects to EPSG:32649, rasterises them onto the 10 m flood grid and reports the share
of each layer that falls inside the new-inundation mask.

Outputs: shared/p4/derived/osm_exposure.csv / .json
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import shapefile  # pyshp
from rasterio.features import rasterize
from rasterio.warp import transform as warp_transform

ROOT = Path(r"D:\Grok_working_space\apmcm-26")
OSM = ROOT / "shared/p4/osm/guangxi"
FLOOD = ROOT / "shared/p3/derived/newflood_final_20260716.tif"
OUT = ROOT / "shared/p4/derived"
AOI_LONLAT = (108.99, 22.44, 109.56, 22.91)      # lon_min, lat_min, lon_max, lat_max


def read_layer(name: str, bbox=AOI_LONLAT):
    """Yield (geometry-dict in EPSG:4326, record) for features intersecting bbox."""
    shp = shapefile.Reader(str(OSM / f"{name}.shp"), encoding="utf-8", encodingErrors="replace")
    fields = [f[0] for f in shp.fields[1:]]
    lon0, lat0, lon1, lat1 = bbox
    kept, bad = [], 0
    for i in range(shp.numRecords):
        try:
            sh = shp.shape(i)
            rec_vals = shp.record(i)
        except Exception:
            bad += 1
            continue
        pts = sh.points
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if max(xs) < lon0 or min(xs) > lon1 or max(ys) < lat0 or min(ys) > lat1:
            continue
        rec = dict(zip(fields, rec_vals))
        parts = list(sh.parts) + [len(pts)]
        segs = []
        for a, b in zip(parts[:-1], parts[1:]):
            if b - a >= 2:
                segs.append([tuple(p) for p in pts[a:b]])
        if segs:
            kept.append((sh.shapeType, segs, rec))
    print(f"  {name}: {len(kept)} features in AOI, {bad} unreadable skipped")
    return kept


def to_lines(kept, src="EPSG:4326", dst="EPSG:32649"):
    out = []
    for _t, segs, rec in kept:
        for seg in segs:
            lon = [p[0] for p in seg]
            lat = [p[1] for p in seg]
            x, y = warp_transform(src, dst, lon, lat)
            out.append((x, y, rec))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import rasterio
    with rasterio.open(FLOOD) as f:
        flood = f.read(1)
        inside = flood != 255
        fld = flood == 1
        tr, crs, shape = f.transform, f.crs, flood.shape
    print(f"AOI {inside.sum() * 1e-4:.1f} km2, inundated {fld.sum() * 1e-4:.2f} km2")

    rows = []

    # ---- roads ----------------------------------------------------------------
    roads = to_lines(read_layer("gis_osm_roads_free_1"))
    geoms = []
    classes = {}
    for x, y, rec in roads:
        if len(x) < 2:
            continue
        geoms.append(({"type": "LineString", "coordinates": list(zip(x, y))}, 1))
        fclass = rec.get("fclass", "unknown")
        classes[fclass] = classes.get(fclass, 0) + 1
    rast = rasterize(geoms, out_shape=shape, transform=tr, fill=0, default_value=1,
                     dtype="uint8", all_touched=True)
    road_px = int(rast.sum())
    road_in = int((rast.astype(bool) & fld).sum())
    # a 10 m pixel crossed by a road holds ~10 m of road (all_touched overcounts a little)
    road_km = road_px * 10 / 1000.0
    road_flood_km = road_in * 10 / 1000.0
    print(f"  roads: {len(geoms)} lines, {road_km:.1f} km, {road_flood_km:.1f} km inundated "
          f"({100 * road_flood_km / max(road_km, 1e-9):.2f}%)")
    rows.append(dict(layer="roads", n_features=len(geoms), total=round(road_km, 2),
                     unit="km", exposed=round(road_flood_km, 2),
                     exposed_pct=round(100 * road_flood_km / max(road_km, 1e-9), 3)))

    # ---- buildings ------------------------------------------------------------
    blds = read_layer("gis_osm_buildings_a_free_1")
    bgeoms = []
    for shp_type, segs, rec in blds:
        for seg in segs:
            lon = [p[0] for p in seg]
            lat = [p[1] for p in seg]
            x, y = warp_transform("EPSG:4326", "EPSG:32649", lon, lat)
            if len(x) >= 4:
                bgeoms.append({"type": "Polygon", "coordinates": [list(zip(x, y))]})
    brast = rasterize([(g, 1) for g in bgeoms], out_shape=shape, transform=tr, fill=0,
                      default_value=1, dtype="uint8", all_touched=True)
    b_mask = brast.astype(bool)
    b_px = int(b_mask.sum())
    b_in = int((b_mask & fld).sum())
    n_bld = len(bgeoms)
    print(f"  buildings: {n_bld} polygons, {b_px * 100 / 1e4:.2f} ha footprint, "
          f"{b_in} pixels ({100 * b_in / max(b_px, 1):.2f}%) inundated")
    rows.append(dict(layer="buildings", n_features=n_bld,
                     total=round(b_px * 100 / 1e4, 2), unit="ha",
                     exposed=round(b_in * 100 / 1e4, 2),
                     exposed_pct=round(100 * b_in / max(b_px, 1), 3)))

    # ---- health / emergency POIs ---------------------------------------------
    pois = read_layer("gis_osm_pois_free_1")
    cat = {}
    for _t, segs, rec in pois:
        fclass = rec.get("fclass", "")
        if fclass not in ("hospital", "clinic", "doctors", "pharmacy", "police",
                          "fire_station", "shelter", "town_hall"):
            continue
        pt = segs[0][0]
        x, y = warp_transform("EPSG:4326", "EPSG:32649", [pt[0]], [pt[1]])
        col, row = ~tr * (x[0], y[0])
        r_, c_ = int(row), int(col)
        hit = (0 <= r_ < shape[0] and 0 <= c_ < shape[1] and fld[r_, c_])
        d = cat.setdefault(fclass, dict(total=0, inundated=0))
        d["total"] += 1
        d["inundated"] += int(bool(hit))
    # Always emit hospital / clinic / shelter rows (including zeros) so the
    # paper claim is backed by a derived table, not by a missing category.
    for k in ("hospital", "clinic", "doctors", "pharmacy", "police",
              "fire_station", "shelter", "town_hall"):
        v = cat.get(k, dict(total=0, inundated=0))
        print(f"  POI {k}: {v['total']} total, {v['inundated']} in the inundation")
        rows.append(dict(layer=f"poi_{k}", n_features=v["total"], total=v["total"],
                         unit="count", exposed=v["inundated"],
                         exposed_pct=round(100 * v["inundated"] / max(v["total"], 1), 3)))

    with open(OUT / "osm_exposure.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["layer", "n_features", "total", "unit",
                                           "exposed", "exposed_pct"])
        w.writeheader()
        w.writerows(rows)
    (OUT / "osm_exposure.json").write_text(json.dumps(
        {"source": "Geofabrik guangxi-latest-free.shp.zip",
         "flood_mask": str(FLOOD), "rows": rows,
         "road_classes": dict(sorted(classes.items(), key=lambda kv: -kv[1])[:15])},
        indent=2), encoding="utf-8")
    print("wrote", OUT / "osm_exposure.csv")


if __name__ == "__main__":
    main()

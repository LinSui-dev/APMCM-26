"""P4 - population exposure of the P3 inundation (WorldPop 2020 UN-adjusted, 100 m).

The 10 m inundation mask is reprojected onto the WorldPop grid with average resampling, so
each population cell receives the inundated *fraction* of its area; exposed population is
then sum(population x fraction).  This avoids the all-or-nothing error of nearest
resampling when a 100 m cell is only partly flooded.

Outputs  shared/p4/derived/pop_exposure.csv  and  .json
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds

ROOT = Path(r"D:\Grok_working_space\apmcm-26")
POP = ROOT / "shared/p4/worldpop/chn_ppp_2020_UNadj.tif"
FLOOD = ROOT / "shared/p3/derived/newflood_final_20260716.tif"
OUT = ROOT / "shared/p4/derived"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with rasterio.open(FLOOD) as f:
        fld = (f.read(1) == 1).astype("float32")
        fb = f.bounds
        src_crs, src_tr = f.crs, f.transform

    with rasterio.open(POP) as p:
        pop_crs, pop_tr = p.crs, p.transform
        bounds = rasterio.warp.transform_bounds(src_crs, pop_crs, *fb)
        win = from_bounds(*bounds, transform=pop_tr)
        win = win.round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, p.width, p.height))
        pop = p.read(1, window=win).astype("float64")
        win_tr = rasterio.windows.transform(win, pop_tr)
        pop_nodata = p.nodata
    print(f"population window {pop.shape}, sum {pop.sum():,.0f}")

    frac = np.zeros(pop.shape, dtype="float32")
    reproject(source=fld, destination=frac, src_transform=src_tr, src_crs=src_crs,
              dst_transform=win_tr, dst_crs=pop_crs, resampling=Resampling.average,
              src_nodata=None, dst_nodata=0.0)
    frac = np.clip(np.nan_to_num(frac), 0.0, 1.0)

    valid = np.ones(pop.shape, bool) if pop_nodata is None else pop != pop_nodata
    pop_v = np.where(valid, pop, 0.0)
    exposed = float((pop_v * frac).sum())
    total = float(pop_v.sum())
    flooded_cells = int((frac > 0.001).sum())
    fully = int((frac > 0.99).sum())

    rows = [dict(metric="study_area_population_2020", value=round(total, 1)),
            dict(metric="population_exposed", value=round(exposed, 1)),
            dict(metric="exposed_fraction_pct", value=round(100 * exposed / max(total, 1), 4)),
            dict(metric="worldpop_cells_touched", value=flooded_cells),
            dict(metric="worldpop_cells_fully_inside", value=fully)]
    for r in rows:
        print(r)
    with open(OUT / "pop_exposure.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["metric", "value"])
        w.writeheader()
        w.writerows(rows)
    (OUT / "pop_exposure.json").write_text(json.dumps(
        {"source": "WorldPop 2020 UN-adjusted, 100 m, chn_ppp_2020_UNadj.tif",
         "method": "average resampling of the 10 m binary mask onto the 100 m population grid",
         "metrics": {r["metric"]: r["value"] for r in rows}}, indent=2), encoding="utf-8")
    print("wrote", OUT / "pop_exposure.csv")


if __name__ == "__main__":
    main()

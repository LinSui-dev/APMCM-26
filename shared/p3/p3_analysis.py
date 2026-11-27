"""Problem 3 - turn transferred flood probabilities into new-inundation products.

For every Sentinel-1 date with a cached probability map this produces

  derived/newflood_<date>.tif   binary new inundation (flooded and not pre-existing water)
  derived/flood_<date>.tif      binary total water seen by the model
  derived/p3_stats.csv          areas, net increase and fractions
  derived/p3_grid_<date>.csv    5 km cells with their new-inundation area / fraction
  derived/p3_maps_<date>.png    optical | SAR | overlay figure for the paper

"New" is defined against the pre-disaster open water of the Sentinel-2 mosaic, so a lake
that already existed before the event never counts as inundation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage as ndi

P3 = Path(r"D:\Grok_working_space\apmcm-26\shared\p3")
DERIVED = P3 / "derived"
PIX_AREA_M2 = 100.0
MIN_COMPONENT = 50          # 0.5 ha at 100 m2 / px
CELL = 500                 # 5 km aggregation cells


def clean(mask: np.ndarray, min_px: int = MIN_COMPONENT) -> np.ndarray:
    m = ndi.binary_closing(mask, np.ones((3, 3)))
    m = ndi.binary_opening(m, np.ones((3, 3)))
    lab, n = ndi.label(m)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = np.where(sizes >= min_px)[0]
        keep = keep[keep > 0]
        m = np.isin(lab, keep)
    # fill holes smaller than min_px (cloud-free gaps inside a flood polygon)
    inv = ~m
    lab2, n2 = ndi.label(inv)
    if n2:
        sizes = np.bincount(lab2.ravel())
        small = np.where(sizes < min_px)[0]
        small = small[small > 0]
        if small.size:
            m |= np.isin(lab2, small)
    return m


def main() -> None:
    sel = json.loads((Path(r"D:\Grok_working_space\apmcm-26\p1-unet-fusion\outputs")
                      / "concat" / "20261126_235633" / "tuning"
                      / "selected_model.json").read_text(encoding="utf-8"))
    thr = float(sel["threshold"])
    with rasterio.open(DERIVED / "preflood_water.tif") as ds:
        pre = ds.read(1)
        prof = ds.profile.copy()
    pre_valid = pre != 255
    pre_water = pre == 1
    rows = []
    for prob_path in sorted(DERIVED.glob("prob_*.tif")):
        date = prob_path.stem.split("_")[1]
        with rasterio.open(prob_path) as ds:
            prob = ds.read(1)
        valid = (prob >= 0) & pre_valid
        flooded = clean((prob >= thr) & valid)
        flooded &= valid
        new = flooded & ~pre_water
        new &= valid
        a_valid = valid.sum() * PIX_AREA_M2
        a_flood = flooded.sum() * PIX_AREA_M2
        a_pre = (pre_water & valid).sum() * PIX_AREA_M2
        a_new = new.sum() * PIX_AREA_M2
        row = dict(
            date=date, threshold=thr,
            valid_area_km2=a_valid / 1e6,
            preflood_water_km2=a_pre / 1e6,
            flooded_total_km2=a_flood / 1e6,
            new_inundation_km2=a_new / 1e6,
            net_increase_km2=(a_flood - a_pre) / 1e6,
            new_fraction_of_valid=float(new.sum() / max(valid.sum(), 1)),
            new_fraction_of_land=float(new.sum() / max((valid & ~pre_water).sum(), 1)),
            flooded_fraction_of_valid=float(flooded.sum() / max(valid.sum(), 1)),
        )
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in row.items()}, ensure_ascii=False))
        for name, mask in (("flood", flooded), ("newflood", new)):
            dst = DERIVED / f"{name}_{date}.tif"
            p = prof.copy()
            p.update(count=1, dtype="uint8", nodata=255)
            tmp = str(dst) + ".part"
            with rasterio.open(tmp, "w", **p) as o:
                o.write(np.where(valid, mask.astype("uint8"), 255).astype("uint8"), 1)
            Path(tmp).replace(dst)
        # 5 km aggregation
        with rasterio.open(prob_path) as ds:
            tr = ds.transform
        h, w = new.shape
        nr, nc = int(np.ceil(h / CELL)), int(np.ceil(w / CELL))
        pad = np.zeros((nr * CELL, nc * CELL), dtype="float32")
        pad[:h, :w] = new
        cell_new = pad.reshape(nr, CELL, nc, CELL).sum(axis=(1, 3))
        pad2 = np.zeros_like(pad)
        pad2[:h, :w] = valid
        cell_valid = pad2.reshape(nr, CELL, nc, CELL).sum(axis=(1, 3))
        out = []
        for i in range(nr):
            for j in range(nc):
                if cell_valid[i, j] == 0:
                    continue
                x = tr.c + (j * CELL + CELL / 2) * tr.a
                y = tr.f + (i * CELL + CELL / 2) * tr.e
                out.append(dict(date=date, row=i, col=j, x_utm=round(x, 1), y_utm=round(y, 1),
                                new_px=int(cell_new[i, j]),
                                new_km2=round(float(cell_new[i, j]) * PIX_AREA_M2 / 1e6, 4),
                                new_frac=round(float(cell_new[i, j] / cell_valid[i, j]), 4)))
        import csv
        with open(DERIVED / f"p3_grid_{date}.csv", "w", newline="", encoding="utf-8") as fh:
            wcsv = csv.DictWriter(fh, fieldnames=list(out[0]))
            wcsv.writeheader()
            wcsv.writerows(out)
    import csv
    if rows:
        with open(DERIVED / "p3_stats.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()

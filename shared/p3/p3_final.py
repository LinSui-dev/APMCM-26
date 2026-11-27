"""Final P3 product for Hengzhou: new inundation, net water change, spatial distribution.

Chosen definition (documented in analysis/p3_hengzhou_note.md)

    new inundation = (multi-look VV backscatter drop  post - pre <= -3 dB)
                     AND NOT pre-existing water (Sentinel-2 derived)
                     AND minimum mapping unit 0.25 ha after 5x5 opening

The -3 dB change criterion is the standard operational threshold for SAR flood
delineation; it is used instead of the absolute GF-3 backscatter threshold because the
Sentinel-1 VV radiometry of this scene is not on the GF-3 HH scale (see p3_variants.py).

Outputs
    derived/newflood_final_<date>.tif     uint8  0/1, masked with 255 outside the AOI
    derived/p3_final_stats.csv            one row per date
    derived/p3_clusters_<date>.csv        the 10 largest inundation clusters
    derived/p3_grid_final_<date>.csv      5 km grid summary
    figures/fig_p3_final_<date>.png       three-panel overview
    figures/fig_p3_zoom_<date>.png        zoom on the main flooded corridor
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from scipy import ndimage as ndi
from rasterio.warp import transform as warp_transform

P3 = Path(r"D:\Grok_working_space\apmcm-26\shared\p3")
DERIVED, FIG = P3 / "derived", P3 / "figures"
PIX_KM2 = 1e-4                     # 10 m x 10 m = 100 m2
PRE = "20260627"
DATES = ["20260704", "20260716"]
DTHR = -3.0
MMU_PX = 25                        # 0.25 ha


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


def main() -> None:
    pre_w = rd(DERIVED / "preflood_water.tif")
    valid = pre_w != 255
    # Official AOI is the existing 10 m raster. Do not apply a latitude cut or
    # township-polygon clip, even if an older exclusion tif is still on disk.
    W = (pre_w == 1) & valid
    pre_db = ml_db(PRE)
    aoi_km2 = float(valid.sum() * PIX_KM2)
    pre_water_km2 = float(W.sum() * PIX_KM2)

    rows = []
    for date in DATES:
        d = ml_db(date) - pre_db
        # Official product rule (same as before, plus residual pre-water cleanup):
        # 3x3 multilook; d <= -3 dB; not pre-event water; close then open with a
        # disk of radius 2 (5x5); MMU 0.25 ha; THEN drop any pre-event water
        # grown back by closing, and re-apply MMU only (no second close/open).
        new = clean((d <= DTHR) & valid & ~W) & ~W
        lab, nlab = ndi.label(new)
        if nlab:
            sz = np.bincount(lab.ravel())
            keep = np.where(sz >= MMU_PX)[0]
            new = np.isin(lab, keep[keep > 0])
        # water present before the event that brightened by the same margin, i.e. dried
        receded = clean(W & (d >= -DTHR), min_px=MMU_PX, disk=2) & W
        post_water_km2 = pre_water_km2 + new.sum() * PIX_KM2 - receded.sum() * PIX_KM2
        row = dict(
            date=date,
            new_inundation_km2=round(float(new.sum() * PIX_KM2), 3),
            new_fraction_of_aoi=round(float(new.sum() / max(valid.sum(), 1)), 5),
            receded_km2=round(float(receded.sum() * PIX_KM2), 3),
            net_increase_km2=round(float((new.sum() - receded.sum()) * PIX_KM2), 3),
            pre_water_km2=round(pre_water_km2, 3),
            post_water_km2=round(post_water_km2, 3),
            aoi_km2=round(aoi_km2, 3),
        )
        rows.append(row)
        print(row)

        prof = dict(driver="GTiff", height=new.shape[0], width=new.shape[1], count=1,
                    dtype="uint8", crs=None, transform=None, nodata=255, compress="deflate")
        with rasterio.open(DERIVED / f"GF3like8bit_{date}_VV.tif") as s:
            prof.update(crs=s.crs, transform=s.transform)
        out = np.where(valid, new.astype("uint8"), np.uint8(255))
        with rasterio.open(DERIVED / f"newflood_final_{date}.tif", "w", **prof) as o:
            o.write(out, 1)
            o.set_band_description(1, "new inundation 1/0, 255 outside AOI")

        # largest clusters
        lab, n = ndi.label(new)
        if n:
            sz = np.bincount(lab.ravel())
            order = np.argsort(sz[1:])[::-1][:10] + 1
            with rasterio.open(DERIVED / f"GF3like8bit_{date}_VV.tif") as s:
                tr, crs = s.transform, s.crs
            crow = []
            for k in order:
                ys, xs = np.where(lab == k)
                lon, lat = warp_transform(
                    crs, "EPSG:4326", [tr.c + (xs.mean() + 0.5) * tr.a],
                    [tr.f + (ys.mean() + 0.5) * tr.e])
                crow.append(dict(cluster=int(k), area_ha=round(float(sz[k] * PIX_KM2 * 100), 2),
                                 centroid_lon=round(float(lon[0]), 5),
                                 centroid_lat=round(float(lat[0]), 5),
                                 n_pixels=int(sz[k])))
            with open(DERIVED / f"p3_clusters_{date}.csv", "w", newline="",
                      encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(crow[0]))
                w.writeheader()
                w.writerows(crow)
            print(f"  largest cluster {crow[0]['area_ha']:.1f} ha at "
                  f"({crow[0]['centroid_lon']}, {crow[0]['centroid_lat']})")

        distance_decay(new, W, valid, date)

        # 5 km grid
        with rasterio.open(DERIVED / f"GF3like8bit_{date}_VV.tif") as s:
            tr, crs = s.transform, s.crs
        cell = max(int(round(500.0 / tr.a)), 1)
        h, w = new.shape
        grow = []
        for r0 in range(0, h, cell):
            for c0 in range(0, w, cell):
                blk = new[r0:r0 + cell, c0:c0 + cell]
                if blk.any():
                    lon, lat = warp_transform(crs, "EPSG:4326",
                                              [tr.c + (c0 + cell / 2) * tr.a],
                                              [tr.f + (r0 + cell / 2) * tr.e])
                    grow.append(dict(row=r0, col=c0,
                                     lon=round(float(lon[0]), 5),
                                     lat=round(float(lat[0]), 5),
                                     area_ha=round(float(blk.sum() * PIX_KM2 * 100), 2)))
        grow.sort(key=lambda z: -z["area_ha"])
        with open(DERIVED / f"p3_grid_final_{date}.csv", "w", newline="",
                  encoding="utf-8") as fh:
            w2 = csv.DictWriter(fh, fieldnames=list(grow[0]))
            w2.writeheader()
            w2.writerows(grow)
        print(f"  {len(grow)} occupied 5 km cells; top cell {grow[0]['area_ha']:.0f} ha "
              f"at ({grow[0]['lon']}, {grow[0]['lat']})")

        fig_overview(date, new, pre_w)
        fig_zoom(date, new, d)

    with open(DERIVED / "p3_final_stats.csv", "w", newline="", encoding="utf-8") as fh:
        w3 = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w3.writeheader()
        w3.writerows(rows)
    # Geographic extent of the 10 m raster, measured from pixel corners (EPSG:4326).
    with rasterio.open(DERIVED / "preflood_water.tif") as s:
        b, crs, tr = s.bounds, s.crs, s.transform
        xs = [b.left, b.right, b.right, b.left]
        ys = [b.bottom, b.bottom, b.top, b.top]
        lons, lats = warp_transform(crs, "EPSG:4326", xs, ys)
        extent = dict(
            crs=str(crs),
            width=int(s.width), height=int(s.height),
            pixel_m=10.0,
            utm_left=float(b.left), utm_bottom=float(b.bottom),
            utm_right=float(b.right), utm_top=float(b.top),
            lon_min=round(float(min(lons)), 6),
            lon_max=round(float(max(lons)), 6),
            lat_min=round(float(min(lats)), 6),
            lat_max=round(float(max(lats)), 6),
        )
        (DERIVED / "p3_raster_extent.json").write_text(
            json.dumps(extent, indent=2), encoding="utf-8")
        print("raster extent", extent)

    (DERIVED / "p3_final_stats.json").write_text(
        json.dumps({"definition": {"change_db": DTHR, "multi_look": 3,
                                   "morphology": "binary closing then opening, disk radius 2 (5x5)",
                                   "min_mapping_unit_ha": MMU_PX * PIX_KM2 * 100,
                                   "post_morphology_preflood_removal": True,
                                   "pre_date": PRE, "pre_water_source": "Sentinel-2 L2A",
                                   "aoi": {
                                       "method": "full_raster",
                                       "rule": "official totals use every valid 10 m pixel of the existing raster",
                                       "latitude_cut": False,
                                       "township_polygon_clip": False,
                                       "note": "Wuli Zhen seat is outside the raster. Yunbiao seat is on the northern edge, but the southern township area lies inside the raster and is included in area totals."}},
                    "rows": rows,
                    "aoi_extent_epsg4326": extent,
                    "pixel_area_m2": 100.0},
                   indent=2), encoding="utf-8")
    print("wrote", DERIVED / "p3_final_stats.csv")


def distance_decay(new: np.ndarray, W: np.ndarray, valid: np.ndarray, date: str) -> None:
    """Test that the detected change is organised around the drainage network.

    If the new-inundation fraction decays monotonically with the distance to the
    pre-existing water bodies, the change is hydrological rather than a uniform
    seasonal backscatter shift.
    """
    dist = ndi.distance_transform_edt(~W) * 10.0        # metres
    land = valid & ~W
    base = float(new[land].mean())
    bins = [0, 100, 250, 500, 1000, 2000, 5000, 10000, 1e9]
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (dist >= a) & (dist < b) & land
        if not m.any():
            continue
        rows.append(dict(dist_from_water_m=f"{a}-{int(min(b, 100000))}",
                         land_km2=round(float(m.sum() * PIX_KM2), 2),
                         new_km2=round(float(new[m].sum() * PIX_KM2), 3),
                         new_fraction_pct=round(float(new[m].mean() * 100), 4),
                         enrichment=round(float(new[m].mean() / base), 3)))
    with open(DERIVED / f"p3_distance_decay_{date}.csv", "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("   ", r)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = [i for i in range(len(rows))]
    ax.plot(x, [r["enrichment"] for r in rows], "o-", lw=1.8)
    ax.axhline(1.0, color="0.6", lw=1, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([r["dist_from_water_m"].replace("-", "\u2013") for r in rows],
                       rotation=45, fontsize=8)
    ax.set_xlabel("Distance to pre-existing water (m)")
    ax.set_ylabel("Enrichment of new inundation (x)")
    ax.set_title(f"Spatial organisation of the detected change, {date}", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_p3_distance_decay_{date}.png", dpi=150)
    plt.close(fig)


def fig_overview(date: str, new: np.ndarray, pre_w: np.ndarray) -> None:
    f = 8
    with rasterio.open(DERIVED / "optical_pre_32649_10m.tif") as s:
        r, g, b = s.read(3)[::f, ::f], s.read(2)[::f, ::f], s.read(1)[::f, ::f]
    with rasterio.open(DERIVED / f"GF3like8bit_{date}_VV_py.tif") as s:
        sar = s.read(1)[::f, ::f]
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
    def stretch(x):
        lo, hi = np.percentile(x[x > 0], [2, 98])
        return np.clip((x - lo) * (255.0 / max(hi - lo, 1)), 0, 255).astype("uint8")
    rgb = np.dstack([stretch(r), stretch(g), stretch(b)])
    ax[0].imshow(rgb)
    ax[0].set_title("Pre-disaster Sentinel-2 (R/G/B)", fontsize=10)
    ax[1].imshow(sar, cmap="gray", vmin=0, vmax=220, interpolation="nearest")
    ax[1].set_title(f"Sentinel-1 VV, {date}", fontsize=10)
    ax[2].imshow(sar, cmap="gray", vmin=0, vmax=220, interpolation="nearest")
    v = new[::f, ::f]
    ax[2].imshow(np.ma.masked_where(~v, v), cmap="autumn", vmin=0, vmax=1, alpha=0.9)
    ax[2].set_title(f"New inundation: {new.sum() * PIX_KM2:.1f} km2", fontsize=10)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Hengzhou study area, {date}", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_p3_final_{date}.png", dpi=150)
    plt.close(fig)


def fig_zoom(date: str, new: np.ndarray, delta: np.ndarray) -> None:
    lab, n = ndi.label(new)
    if n == 0:
        return
    sz = np.bincount(lab.ravel())
    k = int(np.argmax(sz[1:]) + 1)
    ys, xs = np.where(lab == k)
    pad = 220
    r0, r1 = max(ys.min() - pad, 0), min(ys.max() + pad, new.shape[0])
    c0, c1 = max(xs.min() - pad, 0), min(xs.max() + pad, new.shape[1])
    with rasterio.open(DERIVED / f"GF3like8bit_{date}_VV_py.tif") as s:
        sar = s.read(1)[r0:r1, c0:c1]
    with rasterio.open(DERIVED / "optical_pre_32649_10m.tif") as s:
        r, g, b = (s.read(i)[r0:r1, c0:c1] for i in (3, 2, 1))
    def stretch(x):
        lo, hi = np.percentile(x[x > 0], [2, 98])
        return np.clip((x - lo) * (255.0 / max(hi - lo, 1)), 0, 255).astype("uint8")
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(np.dstack([stretch(r), stretch(g), stretch(b)]))
    ax[0].set_title("Sentinel-2 pre-disaster", fontsize=10)
    ax[1].imshow(sar, cmap="gray", vmin=0, vmax=220, interpolation="nearest")
    ax[1].set_title(f"Sentinel-1 VV {date}", fontsize=10)
    ax[2].imshow(delta[r0:r1, c0:c1], cmap="RdBu", vmin=-6, vmax=6,
                 interpolation="nearest")
    ax[2].contour(new[r0:r1, c0:c1], levels=[0.5], colors="k", linewidths=0.8)
    ax[2].set_title("Backscatter change (dB); black = new inundation", fontsize=10)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Largest inundation cluster, {date}", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_p3_zoom_{date}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

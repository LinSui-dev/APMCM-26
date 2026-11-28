"""Calculate reservoir-inclusive change candidates with common valid support."""
from __future__ import annotations

import json
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
from scipy import ndimage as ndi
from rasterio.warp import transform as reproject_points

from problem3_fetch import CACHE, CRS, HEIGHT, NORTH, RESOLUTION, ROOT, WEST, WIDTH


AREA_KM2 = RESOLUTION**2 / 1e6
THRESHOLDS = (2.5, 3.0, 3.5)
FOUR_CONNECTED = ndi.generate_binary_structure(2, 1)
MIN_COMPONENT = math.ceil(2500 / RESOLUTION**2)
RESERVOIRS = ((109.2643738, 22.9441001), (109.3244678, 22.9494131))


def read_optical(date):
    with np.load(CACHE / f"optical_{date}.npz") as source:
        return source["water"].astype(bool), source["coverage"].astype(bool)


def clean(mask, valid):
    # Radius one cell at this resolution. Restrict back to the eligible domain
    # before filtering components so polygon holes cannot create valid area.
    closed = ndi.binary_closing(mask, structure=FOUR_CONNECTED)
    opened = ndi.binary_opening(closed, structure=FOUR_CONNECTED) & valid
    labels, _ = ndi.label(opened, structure=FOUR_CONNECTED)
    size = np.bincount(labels.ravel())
    size[0] = 0
    return size[labels] >= MIN_COMPONENT


def sar_multilook(date):
    with np.load(CACHE / f"vv_{date}.npz") as source:
        power = source["power"]
    finite = np.isfinite(power) & (power > 0)
    power[~finite] = 0
    # The 3x3 sum is sufficient for the ratio. Requiring a full window means
    # zeros in the cloud/footprint gaps never act like a reduction of power.
    avg = ndi.uniform_filter(power, size=3, mode="constant", cval=0)
    full = ndi.minimum_filter(finite, size=3, mode="constant", cval=False)
    score = 10 * np.log10(np.maximum(avg, 1e-10))
    score[~full] = np.nan
    return score


def measures(valid, baseline, event):
    n_valid = int(valid.sum())
    if not n_valid:
        raise ValueError("The two sources have no common valid cells")
    a0 = int((baseline & valid).sum())
    at = int((event & valid).sum())
    new = int((event & ~baseline & valid).sum())
    receded = int((baseline & ~event & valid).sum())
    assert at - a0 == new - receded
    return {"valid_cells": n_valid, "valid_area_km2": n_valid * AREA_KM2,
            "pre_water_km2": a0 * AREA_KM2, "candidate_new_km2": new * AREA_KM2,
            "candidate_receded_km2": receded * AREA_KM2,
            "net_water_change_km2": (new - receded) * AREA_KM2, "water_km2": at * AREA_KM2,
            "candidate_new_pct_of_valid": 100 * new / n_valid}


def radar_change(valid, baseline, delta, threshold):
    land = valid & ~baseline
    water = valid & baseline
    new = clean(land & (delta <= -threshold), land)
    receded = clean(water & (delta >= threshold), water)
    return new, (water & ~receded) | new


def draw_panel(axis, array, title, cmap, norm):
    extent = (WEST / 1000, (WEST + WIDTH * RESOLUTION) / 1000,
              (NORTH - HEIGHT * RESOLUTION) / 1000, NORTH / 1000)
    shown = axis.imshow(array, cmap=cmap, norm=norm, extent=extent, interpolation="nearest", rasterized=True)
    axis.axhline(2533.850, color="#111E35", linewidth=.68, linestyle="--")
    x, y = reproject_points("EPSG:4326", CRS, [p[0] for p in RESERVOIRS], [p[1] for p in RESERVOIRS])
    axis.scatter(np.array(x) / 1000, np.array(y) / 1000, s=15, marker="^", facecolor="#FFFDF5",
                 edgecolor="#111E35", linewidth=.65, zorder=4)
    axis.set_title(title, loc="left", fontsize=10)
    axis.set_xlabel("UTM easting (km)", fontsize=8)
    axis.tick_params(labelsize=8)
    return shown


def main():
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    before_apr, valid_apr = read_optical("2026-04-09")
    before_may, valid_may = read_optical("2026-05-31")
    baseline_valid = valid_may | valid_apr
    baseline = np.where(valid_may, before_may, before_apr) & baseline_valid
    event_water, event_valid = read_optical("2026-07-10")
    optical_valid = baseline_valid & event_valid
    area_full = WIDTH * HEIGHT * AREA_KM2
    rows = np.arange(HEIGHT)[:, None]
    north = (NORTH - (rows + 0.5) * RESOLUTION) > 2533850
    south = (NORTH - (rows + 0.5) * RESOLUTION) < 2483360
    east = (WEST + (np.arange(WIDTH)[None, :] + 0.5) * RESOLUTION) > 351280
    archived_window = ~(north | south | east)
    out = {"status": "candidate spatial estimates", "grid_km2": area_full, "pixel_m": RESOLUTION,
           "optical_2026-07-10": measures(optical_valid, baseline, event_water), "radar": {},
           "before_optical_2026-05-31_clear_pct": 100 * float(valid_may.mean()),
           "before_optical_composite_clear_pct": 100 * float(baseline_valid.mean()),
           "time_transfer": "SAR 2026-06-27 baseline; SAR follow-up 2026-07-16; optical comparator 2026-07-10.",
           "provenance": manifest}
    out["optical_2026-07-10"]["clear_support_pct_of_grid"] = 100 * float(optical_valid.mean())
    out["optical_2026-07-10"]["new_north_of_archive_km2"] = float((event_water & ~baseline & optical_valid & north).sum()) * AREA_KM2
    before_sar = sar_multilook("2026-06-27")
    dates = ("2026-07-04", "2026-07-16")
    change = {date: sar_multilook(date) - before_sar for date in dates}
    valid = baseline_valid & np.isfinite(change[dates[0]]) & np.isfinite(change[dates[1]])
    panels = []
    for date in dates:
        for threshold in THRESHOLDS:
            new, water = radar_change(valid, baseline, change[date], threshold)
            summary = measures(valid, baseline, water)
            assert summary["candidate_new_km2"] == int(new.sum()) * AREA_KM2
            summary["valid_pct_of_grid"] = 100 * float(valid.mean())
            summary["north_candidate_km2"] = float((new & north).sum()) * AREA_KM2
            summary["north_valid_km2"] = float((valid & north).sum()) * AREA_KM2
            summary["candidate_within_archive_km2"] = float((new & archived_window).sum()) * AREA_KM2
            out["radar"].setdefault(date, {})[str(threshold)] = summary
            if threshold == 3.0:
                common = valid & optical_valid
                optical_new = event_water & ~baseline & common
                union = ((new | optical_new) & common).sum()
                overlap = (new & optical_new).sum()
                summary["optical_radar_common_support_km2"] = int(common.sum()) * AREA_KM2
                summary["optical_radar_candidate_overlap_km2"] = int(overlap) * AREA_KM2
                summary["optical_radar_candidate_jaccard"] = float(overlap / union) if union else None
                panels.append(np.where(valid, np.where(new, 3, np.where(baseline & water, 2,
                                                                       np.where(baseline, 4, 1))), 0).astype(np.uint8))
    panels.insert(1, np.where(optical_valid, np.where(event_water & ~baseline, 3,
                                                     np.where(event_water & baseline, 2,
                                                              np.where(baseline, 4, 1))), 0).astype(np.uint8))
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.1), layout="constrained", sharex=True, sharey=True)
    names = ("4 July  •  SAR", "10 July  •  clear optical", "16 July  •  SAR")
    cmap = ListedColormap(["#CFD3DB", "#FFFFFF", "#194877", "#00969F", "#993E12"])
    norm = BoundaryNorm(np.arange(-.5, 5.5, 1), cmap.N)
    for axis, panel, name in zip(axes, panels, names):
        shown = draw_panel(axis, panel, name, cmap, norm)
    axes[0].set_ylabel("UTM northing (km)", fontsize=8)
    legend = fig.colorbar(shown, ax=axes, orientation="horizontal", shrink=.66, aspect=35, ticks=np.arange(5), pad=.03)
    legend.ax.set_xticklabels(["Unavailable", "Land", "Retained water", "New candidate", "Retreat proxy"], fontsize=8)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "q3_reservoir_case.pdf", dpi=350)
    plt.close(fig)
    (ROOT / "results" / "q3_reservoir_case.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: out[key] for key in ("grid_km2", "optical_2026-07-10", "radar")}, indent=2), file=sys.stdout)


if __name__ == "__main__":
    main()

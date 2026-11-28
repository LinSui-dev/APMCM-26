"""Reconcile the frozen Hengzhou area tables and make equal-scale spatial comparisons."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import EngFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "q3_inputs"
THRESHOLD_PCT = (3.21495642719835, 17.82083815418784, 78.91527648208687)
DATES = ("20260704", "20260716")
COLOR = ("#007C91", "#AD5619")


def csv_rows(name):
    with (INPUT / name).open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def grid(date, extent):
    height, width = extent["height"], extent["width"]
    area = np.zeros((math.ceil(height / 50), math.ceil(width / 50)), dtype=np.int32)
    for row in csv_rows(f"p3_grid_final_{date}.csv"):
        y, x = int(row["row"]), int(row["col"])
        count = int(Decimal(row["area_ha"]) * 100)
        assert y % 50 == x % 50 == 0 and 0 <= y < height and 0 <= x < width
        assert area[y // 50, x // 50] == 0 and 0 < count <= min(50, height - y) * min(50, width - x)
        area[y // 50, x // 50] = count
    return area


def archive():
    extent = json.loads((INPUT / "p3_raster_extent.json").read_text(encoding="utf-8"))
    stats = list(csv_rows("p3_final_stats.csv"))
    sensitivity = csv_rows("p3_threshold_sensitivity.csv")
    grids = {date: grid(date, extent) for date in DATES}
    result = {"inputs_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                                for file in sorted(INPUT.iterdir()) if file.is_file()}, "dates": {}}
    for row in stats:
        date = row["date"]
        new = float(row["new_inundation_km2"])
        area = grids[date]
        domain = float(row["aoi_km2"])
        receded = float(row["receded_km2"])
        net = float(row["net_increase_km2"])
        post = float(row["post_water_km2"])
        pre = float(row["pre_water_km2"])
        # Independent rounding of two operands and of their difference permits 0.0015 km².
        assert abs(new - receded - net) <= 0.0015000001
        assert abs(post - pre - net) <= 0.0015000001
        assert abs(new / domain - float(row["new_fraction_of_aoi"])) <= 0.000005
        area_from_grid = float(area.sum() / 1e4)
        assert abs(area_from_grid - new) <= 0.00050001
        distance = csv_rows(f"p3_distance_decay_{date}.csv")
        distance_area = sum(float(bin_row["new_km2"]) for bin_row in distance)
        assert abs(distance_area - new) <= (len(distance) + 1) * 0.0005
        clusters = csv_rows(f"p3_clusters_{date}.csv")
        assert all(float(row["area_ha"]) == int(row["n_pixels"]) / 100 for row in clusters)
        top_cluster = max(clusters, key=lambda row: float(row["area_ha"]))
        result["dates"][date] = {**row, "grid_area_km2": area_from_grid,
                                 "positive_cells": int(np.count_nonzero(area)),
                                 "within_500_m_share_pct": 100 * sum(float(item["new_km2"])
                                                                     for item in distance[:3]) / distance_area,
                                 "largest_cluster": top_cluster}

    first, last = (grids[date] for date in DATES)
    a, b = first > 0, last > 0
    common = a & b
    result["grid_transition"] = {
        "cell_size_m": 500,
        "shared_positive_cells": int(common.sum()),
        "early_only_positive_cells": int((a & ~b).sum()),
        "followup_only_positive_cells": int((~a & b).sum()),
        "cell_occupancy_jaccard": float(common.sum() / (a | b).sum()),
        "followup_candidate_km2_in_early_positive_cells": float(last[common].sum() / 1e4),
    }
    result["threshold_sensitivity"] = [
        {**row, "new_pct_at_unrounded_area": 100 * float(row["new_inundation_km2"]) / float(row["aoi_km2"]),
         "arithmetic_q2_patch_grade": 1 + sum(100 * float(row["new_inundation_km2"]) / float(row["aoi_km2"]) >= x
                                               for x in THRESHOLD_PCT)}
        for row in sensitivity
    ]
    return extent, result, grids


def draw_maps(extent, grids):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8), layout="constrained", sharey=True)
    x = np.r_[np.arange(extent["utm_left"], extent["utm_right"], 500), extent["utm_right"]] / 1000
    y = np.r_[np.arange(extent["utm_top"], extent["utm_bottom"], -500), extent["utm_bottom"]] / 1000
    first, last = (grids[date] / 100 for date in DATES)
    clim = max(first.max(), last.max())
    for axis, area, title in zip(axes[:2], (first, last), ("4 July 2026", "16 July 2026")):
        shown = axis.pcolormesh(x, y, np.ma.masked_equal(area, 0), cmap="viridis", vmin=0, vmax=clim)
        axis.set_title(title, loc="left", fontsize=11)
    fig.colorbar(shown, ax=axes[:2], fraction=.038, label="Candidate area (ha)")
    diff = last - first
    delta = axes[2].pcolormesh(x, y, np.ma.masked_equal(diff, 0), cmap="RdBu", norm=TwoSlopeNorm(0, -clim, clim))
    axes[2].set_title("16 July minus 4 July", loc="left", fontsize=11)
    fig.colorbar(delta, ax=axes[2], fraction=.055, label="Change in candidate area (ha)")
    for axis in axes:
        axis.set_facecolor("#F2F5F4")
        axis.set_aspect("equal")
        axis.tick_params(labelsize=8)
        axis.set_xlabel("UTM easting (km)", fontsize=9)
    axes[0].set_ylabel("UTM northing (km)", fontsize=9)
    fig.savefig(ROOT / "figures" / "q3_archived_maps.pdf")
    plt.close(fig)


def draw_diagnostics(result):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 2.85), layout="constrained", width_ratios=[1.13, 1])
    for date, label, color in zip(DATES, ("4 July", "16 July"), COLOR):
        rows = csv_rows(f"p3_distance_decay_{date}.csv")
        x = [math.sqrt(max(float(lo), 25) * float(hi)) for lo, hi in (row["dist_from_water_m"].split("-") for row in rows)]
        axes[0].plot(x, [float(row["enrichment"]) for row in rows], "o-", label=label, color=color, linewidth=1.6)
    axes[0].axhline(1, color="#66726F", ls="--", linewidth=.9)
    axes[0].set_xscale("log")
    axes[0].xaxis.set_major_formatter(EngFormatter(unit="m", sep=" "))
    axes[0].set_xlabel("Distance to pre-event water (band midpoint)")
    axes[0].set_ylabel("Candidate-area enrichment")
    axes[0].legend(frameon=False)
    rows = sorted(result["threshold_sensitivity"], key=lambda row: float(row["dthr_db"]))
    axes[1].plot([float(row["dthr_db"]) for row in rows],
                 [float(row["new_inundation_km2"]) for row in rows], "o-", color=COLOR[1], linewidth=1.6)
    axes[1].axhline(float(rows[0]["aoi_km2"]) * THRESHOLD_PCT[0] / 100,
                    color="#66726F", ls="--", linewidth=.9, label="Patch cutpoint scaled to area")
    axes[1].set_xlabel("Follow-up VV cutoff (dB)")
    axes[1].set_ylabel("Candidate area (km²)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, .92))
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", linewidth=.45, alpha=.35)
    fig.savefig(ROOT / "figures" / "q3_archived_diagnostics.pdf")
    plt.close(fig)


if __name__ == "__main__":
    extent, audit, grids = archive()
    (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results" / "q3_archive_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    draw_maps(extent, grids)
    draw_diagnostics(audit)

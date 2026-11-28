"""Reproduce the 1 km screening analysis from the archived Hengzhou overlays."""

from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
INPUT = OUT / "q4_inputs"
FIG = ROOT / "figures"
WEIGHTS = {
    "baseline": [0.15, 0.15, 0.10, 0.35, 0.25],
    "hazard_emphasis": [0.24, 0.24, 0.12, 0.25, 0.15],
    "population_emphasis": [0.10, 0.10, 0.10, 0.55, 0.15],
    "road_emphasis": [0.10, 0.10, 0.10, 0.20, 0.50],
}
SHELTERS = [
    "Xiaoyi First Junior Middle School", "Xiaoyi Campus of Hengzhou No. 2 High School",
    "Maling Town Middle School", "Hengzhou Town No. 5 Junior Middle School",
]


def load_json(filename):
    return json.loads((INPUT / filename).read_text(encoding="utf-8"))


def percentile_cap(values):
    positives = values[values > 0]
    scale = float(np.quantile(positives, 0.95)) if len(positives) else 1.0
    return np.clip(values / scale, 0, 1), scale


def score_grid(grid):
    # Differences in edge-cell denominators are preserved.
    grid["flood_share"] = grid.new_km2 / grid.area_km2
    cut = np.quantile(grid.loc[grid.new_km2 > 0, "flood_share"], [0.50, 0.75, 0.90])
    grid["grade"] = np.searchsorted(cut, grid.flood_share, side="right")
    indicators = {}
    scales = {}
    for name in ("new_km2", "flood_share", "pop_exposed", "road_flooded_km"):
        indicators[name], scales[name] = percentile_cap(grid[name])
    design = np.column_stack((
        indicators["new_km2"], indicators["flood_share"], (grid.grade / 3).to_numpy(),
        indicators["pop_exposed"], indicators["road_flooded_km"],
    ))
    count = int(np.ceil(0.05 * len(grid)))
    selections = {}
    for name, weights in WEIGHTS.items():
        assert np.isclose(sum(weights), 1)
        grid[name] = design @ np.asarray(weights)
        selections[name] = set(grid.nlargest(count, name).index)
    grid["hazard_only"] = design[:, :3] @ np.array([0.375, 0.375, 0.25])
    selections["hazard_only"] = set(grid.nlargest(count, "hazard_only").index)
    grid["baseline_rank"] = grid.baseline.rank(method="first", ascending=False).astype(int)
    grid["weight_top_count"] = sum(grid.index.isin(selections[name]) for name in WEIGHTS)
    grid["road_overlap_share"] = np.divide(
        grid.road_flooded_km, grid.road_km, out=np.zeros(len(grid)), where=grid.road_km > 0
    )
    return cut, scales, selections


def geographic_distance(lon, lat, other_lon, other_lat):
    """Haversine distance in kilometres, allowing vectorised reference points."""
    p1, p2 = np.radians(lat), np.radians(other_lat)
    dlon = np.radians(np.asarray(other_lon) - lon)
    a = np.sin((p2 - p1) / 2)**2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2)**2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def grid_extent(grid, extent):
    """Compute archived block geometry in its own metre-coordinate grid."""
    left = extent["utm_left"] + grid.col.to_numpy() * 1000
    right = np.minimum(left + 1000, extent["utm_right"])
    top = extent["utm_top"] - grid.row.to_numpy() * 1000
    bottom = np.maximum(top - 1000, extent["utm_bottom"])
    return left, right, bottom, top


def screen_shelters(grid, extent, metadata):
    # A locally fitted coordinate transform only assigns review neighbourhoods.
    # The reference-location CRS is undocumented, so buffers are sensitivity cases.
    left, right, bottom, top = grid_extent(grid, extent)
    centre = np.column_stack(((left + right) / 2, (bottom + top) / 2))
    offsets = np.array([grid.lon.mean(), grid.lat.mean()])

    def features(lon, lat):
        x, y = np.broadcast_arrays(np.asarray(lon), np.asarray(lat))
        x, y = x - offsets[0], y - offsets[1]
        return np.column_stack((np.ones(x.size), x, y, x * y, x * x, y * y))

    design = features(grid.lon, grid.lat)
    model = np.linalg.lstsq(design, centre, rcond=None)[0]
    residual = float(np.linalg.norm(design @ model - centre, axis=1).max())
    if residual > 2:
        raise ValueError(f"Grid centroids do not match expected block geometry ({residual:.2f} m).")

    records = []
    for name, site in zip(SHELTERS, metadata["features"], strict=True):
        lon, lat = site["gdm"]["coordinates"][0]
        e, n = (features(lon, lat) @ model)[0]
        distance = np.hypot(np.maximum(np.maximum(left - e, e - right), 0),
                            np.maximum(np.maximum(bottom - n, n - top), 0))
        for radius in (250, 500, 1000):
            possible = grid.loc[distance <= radius + residual]
            records.append({
                "site": name, "registry_id": site["id"], "lon": lon, "lat": lat,
                "approximate_easting_m": e, "approximate_northing_m": n,
                "radius_m": radius, "touched_cells": len(possible),
                "candidate_positive_cells": int((possible.new_km2 > 0).sum()),
                "road_overlap_cells": int((possible.road_flooded_km > 0).sum()),
                "candidate_area_ceiling_ha": float(possible.new_km2.sum() * 100),
                "road_overlap_ceiling_km": float(possible.road_flooded_km.sum()),
                "max_screening_priority": float(possible.baseline.max()) if len(possible) else None,
            })
    return pd.DataFrame(records), residual


def draw_figures(grid, shelters, extent, selection_stats):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    left, _, _, top = grid_extent(grid, extent)
    nx, ny = grid.col.max() + 1, grid.row.max() + 1
    xx = np.r_[left[grid.row == 0], extent["utm_right"]] / 1000
    yy = np.r_[top[grid.col == 0], extent["utm_bottom"]] / 1000
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), layout="constrained")
    for ax, feature, name, cmap, vmax in zip(
        axes, ["hazard_only", "baseline"], ["Flood indicators", "Composite screening"],
        ["YlOrBr", "viridis"], [1, 1],
    ):
        values = np.full((ny, nx), np.nan)
        values[grid.row, grid.col] = grid[feature]
        im = ax.pcolormesh(xx, yy, values, cmap=cmap, vmin=0, vmax=vmax,
                          edgecolors="face", linewidth=0.04)
        ax.set(xlabel="UTM east (km)", ylabel="UTM north (km)", title=name, aspect="equal")
        fig.colorbar(im, ax=ax, shrink=0.72, label="Score")
        ax.ticklabel_format(useOffset=False)
    for j, site in enumerate(shelters[shelters.radius_m == 500].itertuples(), start=1):
        position = (site.approximate_easting_m / 1000, site.approximate_northing_m / 1000)
        axes[1].scatter(*position, s=28, marker="D", c="white", edgecolors="#272735",
                        linewidths=0.8, zorder=4)
        axes[1].annotate(f"S{j}", position, xytext=(4, [3, -9, 3, 3][j-1]),
                         textcoords="offset points", color="white", fontsize=7, weight="bold", zorder=5)
    fig.savefig(FIG / "q4_priority_map.pdf")
    plt.close(fig)

    cases = ["hazard_only", *WEIGHTS]
    labels = ["Flood only", "Composite", "Flood emphasis", "Population emphasis", "Road emphasis"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), layout="constrained", sharey=True)
    for ax, column, label in zip(axes, ["pop_exposed_share", "road_flooded_share"],
                                 ["Population overlap", "Road overlap"]):
        heights = [selection_stats[k][column] * 100 for k in cases]
        bars = ax.barh(labels, heights, color=["#8c99a4", "#236b80", "#67a0ad", "#67a0ad", "#67a0ad"])
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set(xlim=(0, max(heights) * 1.23), xlabel="Share of regional overlap (%)", title=label)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.savefig(FIG / "q4_priority_tradeoff.pdf")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    grid = pd.read_csv(INPUT / "p4_grid_1km_20260716.csv")
    summary = load_json("p4_summary_20260716.json")
    extent = load_json("p3_raster_extent.json")
    terrain = load_json("p4_terrain.json")
    osm = load_json("osm_exposure.json")
    assert not grid.duplicated(["row", "col"]).any() and len(grid) == summary["cells"]
    assert (grid.area_km2 > 0).all() and (grid.new_km2 <= grid.area_km2).all()
    assert (grid.pop_exposed <= grid["pop"] + 0.05).all()
    assert (grid.road_flooded_km <= grid.road_km).all()
    assert abs(grid.new_km2.sum() - summary["new_inundation_km2"]) < 0.005
    assert abs(grid.area_km2.sum() - summary["aoi_km2"]) < 0.005
    assert abs(grid.pop_exposed.sum() - summary["grid_population_exposed"]) < 0.051
    cut, scales, selections = score_grid(grid)
    shelters, residual = screen_shelters(grid, extent, load_json("hengzhou_facility_and_timing_sources.json"))
    aggregate = {}
    metrics = ["new_km2", "pop_exposed", "road_flooded_km"]
    for key, rows in selections.items():
        subset = grid.loc[sorted(rows)]
        aggregate[key] = {"cells": len(rows)}
        for field in metrics:
            name = "road_flooded" if field == "road_flooded_km" else field
            aggregate[key][field] = float(subset[field].sum())
            aggregate[key][f"{name}_share"] = float(subset[field].sum() / grid[field].sum())
        aggregate[key]["common_with_baseline"] = len(rows & selections["baseline"])
        aggregate[key]["jaccard_baseline"] = len(rows & selections["baseline"]) / len(rows | selections["baseline"])
    robust_cells = grid.weight_top_count.eq(len(WEIGHTS))
    report = {
        "source": "Q3 16 July 2026 follow-up candidate and frozen Q4 derived overlays",
        "grade_thresholds": cut.tolist(),
        "grade_counts": grid.grade.value_counts().sort_index().to_dict(),
        "normalization_q95": scales, "weights": WEIGHTS,
        "totals": {key: float(grid[key].sum()) for key in ("area_km2", "new_km2", "pop",
                                                           "pop_exposed", "road_km", "road_flooded_km")},
        "buildings": next(record for record in osm["rows"] if record["layer"] == "buildings"),
        "candidate_cropland_km2": summary["lc_cropland_flooded_km2"],
        "terrain_median_elevation_m": {name: terrain[name]["z_median"]
                                      for name in ("new_inundation", "pre_event_water", "dry_land")},
        "terrain_median_slope_degrees": {name: terrain[name]["slope_median"]
                                         for name in ("new_inundation", "pre_event_water", "dry_land")},
        "positive_cells": int((grid.new_km2 > 0).sum()),
        "hotspots_in_all_four_weight_cases": int(robust_cells.sum()),
        "selection_comparison": aggregate,
        "shelter_neighbourhood_local_transform_max_residual_m": residual,
        "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(INPUT.iterdir()) if p.is_file()},
    }
    grid.to_csv(OUT / "q4_ranked_grid.csv", index=False, float_format="%.9g")
    shelters.to_csv(OUT / "q4_shelter_screen.csv", index=False, float_format="%.9g")
    (OUT / "q4_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    draw_figures(grid, shelters, extent, aggregate)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

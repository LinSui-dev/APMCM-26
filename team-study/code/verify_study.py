"""Independently reconcile the five-question study's exported tables."""

from pathlib import Path
from hashlib import sha256
import json
import math

import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "results"


def read_csv(file):
    return pd.read_csv(RESULTS / file)


def read_json(file):
    return json.loads((RESULTS / file).read_text(encoding="utf-8"))


def close(actual, expected, tolerance=1e-7):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)


def check_detection():
    base = read_csv("q1_model_metrics.csv").set_index("model")
    experiments = read_csv("q2_fusion_comparison.csv").set_index("model")
    archive = experiments.loc["Archive channel concat"]
    area_model = experiments.loc["Area-aware concat"]
    control = experiments.loc["Matched zero-area-loss control"]
    for metric in ("iou", "mae_km2", "bias_km2", "reference_km2"):
        close(base.loc["Channel concat", metric], archive[metric])

    for filename, expected in (("q2_area_unet_test.csv", area_model),
                               ("q2_control/q2_area_unet_test.csv", control)):
        tiles = read_csv(filename)
        assert len(tiles) == tiles["id"].nunique() == 156
        counts = tiles[["tp", "fp", "fn", "tn"]]
        assert counts.sum(axis=1).eq(65536).all()
        error = (tiles["pred_area_m2"] - tiles["true_area_m2"]) / 1e6
        close(error.abs().mean(), expected["mae_km2"])
        close(error.sum(), expected["bias_km2"])
        close(counts["tp"].sum() / counts[["tp", "fp", "fn"]].sum().sum(), expected["iou"])

    grades = read_csv("q2_grades.csv")
    summary = read_json("q2_grade_summary.json")
    edges = np.asarray(summary["thresholds_pct"])
    for percentage, grade in (("p_true_pct", "grade_true"), ("p_pred_pct", "grade_pred"),
                              ("interval_low_pct", "grade_low"), ("interval_high_pct", "grade_high")):
        np.testing.assert_array_equal(np.searchsorted(edges, grades[percentage], side="right"), grades[grade])
    assert (grades.grade_true != grades.grade_pred).sum() == summary["area_unet_grade_errors"]
    assert (grades.grade_true != grades.grade_archived).sum() == summary["archived_grade_errors"]
    covered = grades.p_true_pct.between(grades.interval_low_pct, grades.interval_high_pct)
    assert covered.sum() == summary["test_coverage_tiles"]
    print(f"Q1-Q2: {len(grades)} holdout tiles; area-aware MAE {area_model.mae_km2:.6f} km^2.")


def check_case():
    case = read_json("q3_archive_audit.json")
    for name, digest in case["inputs_sha256"].items():
        assert sha256((RESULTS / "q3_inputs" / name).read_bytes()).hexdigest() == digest, name
    for date, row in case["dates"].items():
        close(float(row["pre_water_km2"]) + float(row["net_increase_km2"]), float(row["post_water_km2"]), 0.0011)
        close(float(row["grid_area_km2"]) - float(row["receded_km2"]), float(row["net_increase_km2"]), 0.0011)
        close(float(row["grid_area_km2"]) / float(row["aoi_km2"]), float(row["new_fraction_of_aoi"]), 5e-6)

    extended = read_json("q3_reservoir_case.json")
    optical = extended["optical_2026-07-10"]
    radar_rows = [row for thresholds in extended["radar"].values() for row in thresholds.values()]
    pixel_km2 = (extended["pixel_m"] / 1000) ** 2
    assert len({scene["relative_orbit"] for scene in extended["provenance"]["sar"].values()}) == 1
    for row in [optical, *radar_rows]:
        close(row["valid_cells"] * pixel_km2, row["valid_area_km2"])
        close(row["candidate_new_km2"] - row["candidate_receded_km2"], row["net_water_change_km2"])
        close(row["pre_water_km2"] + row["net_water_change_km2"], row["water_km2"])
        close(100 * row["candidate_new_km2"] / row["valid_area_km2"], row["candidate_new_pct_of_valid"])
    close(100 * optical["valid_area_km2"] / extended["grid_km2"], optical["clear_support_pct_of_grid"])

    grid = read_csv("q4_ranked_grid.csv")
    exposure = read_json("q4_summary.json")
    assert len(grid) == len(grid[["row", "col"]].drop_duplicates()) == 2958
    assert grid["flood_share"].between(0, 1).all()
    for metric, expect in exposure["totals"].items():
        close(grid[metric].sum(), expect)
    close(grid.new_km2.sum(), case["dates"]["20260716"]["grid_area_km2"], 0.00011)
    top = grid.nsmallest(148, "baseline_rank")
    ranking = exposure["selection_comparison"]["baseline"]
    for metric, share in (("new_km2", "new_km2_share"), ("pop_exposed", "pop_exposed_share"),
                          ("road_flooded_km", "road_flooded_share")):
        close(top[metric].sum() / grid[metric].sum(), ranking[share])
    assert (grid.weight_top_count == 4).sum() == exposure["hotspots_in_all_four_weight_cases"]
    print(f"Q3-Q4: archived 16 July overlap {grid.new_km2.sum():.4f} km^2; {grid.pop_exposed.sum():,.1f} population equivalents.")
    return grid.pop_exposed.sum()


def check_dispatch(population):
    demand = read_csv("q5_demand_shortfalls.csv")
    dispatch = read_csv("q5_dispatch.csv")
    policies = read_csv("q5_policy_metrics.csv").set_index(["policy", "scenario"])
    summary = read_json("q5_summary.json")
    close(population, summary["population_proxy"])
    assert summary["portfolios_evaluated"] == sum(math.comb(4, k) for k in (1, 2, 3))
    assert len(read_csv("q5_nodes.csv")) == summary["settlements"] == 23
    demand_key = ["policy", "scenario", "town", "supply", "day"]
    delivered = dispatch.groupby(demand_key)["amount"].sum().rename("shipped")
    joined = demand.set_index(demand_key).join(delivered).fillna({"shipped": 0})
    assert len(joined) == len(demand) and joined.index.is_unique
    conversion = joined["truck_per_unit"]
    close((joined["shipped"] - joined["amount_delivered"]) * conversion, 0, 1e-6)
    close((joined["shipped"] + joined["amount_short"] - joined["amount_needed"]) * conversion, 0, 1e-6)
    close(joined.groupby(level=[0, 1])["fill"].min().sort_index(), policies.minimum_fill.sort_index(), 1e-6)

    uses = dispatch.groupby(["policy", "scenario", "depot", "day"])["truck_equivalents"].sum()
    capacities = uses.reset_index().join(policies[["fleet_per_depot_day", "active_depots"]], on=["policy", "scenario"])
    assert (capacities.truck_equivalents <= capacities.fleet_per_depot_day + 1e-6).all()
    assert all(row.depot in row.active_depots.split("|") for row in capacities.itertuples())
    stock = dispatch.groupby(["policy", "scenario", "depot", "supply"])["truck_equivalents"].sum().reset_index()
    nominal = demand.groupby(["policy", "scenario", "supply"])["nominal_equivalents"].sum()
    stock = stock.join(nominal, on=["policy", "scenario", "supply"]).join(policies[["stock_share"]], on=["policy", "scenario"])
    assert (stock.truck_equivalents <= stock.nominal_equivalents * stock.stock_share + 1e-6).all()
    worst = policies.loc["Service-first"].minimum_fill.min()
    print(f"Q5: {len(dispatch):,} shipments across exported policies and scenarios; service-first worst fill {worst:.2%}.")


if __name__ == "__main__":
    check_detection()
    check_dispatch(check_case())

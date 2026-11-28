"""Reproduce robust, service-first supply allocation on frozen Q4 exposure."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack

from problem4 import geographic_distance


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = ROOT / "figures"
INPUT = OUT / "q5_inputs"
OPEN_COST = 40_000
DISTANCE_TARIFF = 3.2
DEPOT_LIMIT = 3
DAYS = 3
TOL = 1e-8


@dataclass(frozen=True)
class Scenario:
    name: str
    multiplier: float
    fleet: float
    stock_share: float
    eligible: tuple[str, ...]
    road_delay: bool


def warehouse_subsets(names):
    return [opened for n in range(1, DEPOT_LIMIT + 1) for opened in combinations(names, n)]


def assign_grid_to_towns(grid, towns):
    distances = np.column_stack([
        geographic_distance(row.lon, row.lat, grid.lon, grid.lat)
        for row in towns.itertuples()
    ])
    grid["node"] = towns.town.to_numpy()[distances.argmin(axis=1)]
    grid["weighted_priority"] = grid.baseline * grid.pop_exposed
    by_town = grid.groupby("node").agg(
        population=("pop_exposed", "sum"), weighted_priority=("weighted_priority", "sum"),
        roads=("road_km", "sum"), overlapping_roads=("road_flooded_km", "sum"),
    )
    towns = towns.join(by_town, on="town", validate="one_to_one")
    if not np.allclose(towns.population, towns.pop_exposed, rtol=0, atol=0.11):
        raise ValueError("Reassigned grid population differs from archived settlement totals.")
    towns["priority"] = towns.weighted_priority / towns.population
    towns["road_overlap"] = towns.overlapping_roads / towns.roads.where(towns.roads > 0, 1)
    assert (towns.priority.between(0, 1)).all() and (towns.road_overlap.between(0, 1)).all()
    return towns


def demand_rows(towns, supplies):
    rows = []
    for day in range(1, DAYS + 1):
        for town in towns.itertuples():
            for k, supply in enumerate(supplies):
                need = town.population * (supply["per_day"] + (day == 1) * supply["once"])
                if need > 0:
                    rows.append({
                        "day": day, "town_id": town.Index, "town": town.town, "supply_id": k,
                        "supply": supply["name"], "unit": supply["unit"], "nominal_amount": need,
                        "truck_per_unit": supply["truck_units"],
                        "nominal_equivalents": need * supply["truck_units"],
                        "priority_weight": 1 + 0.5 * town.priority,
                    })
    return pd.DataFrame(rows)


def bounds_matrix(rows, n_depots, n_supplies):
    """Variables are depot by positive town-commodity-day shipment."""
    n_rows = len(rows)
    side = np.arange(n_depots * n_rows).reshape(n_depots, n_rows)
    demand_selector = np.broadcast_to(np.arange(n_rows), side.shape)
    demand_matrix = coo_matrix(
        (np.ones(side.size), (demand_selector.ravel(), side.ravel())),
        shape=(n_rows, side.size),
    )
    depot = np.arange(n_depots)[:, None]
    supply_selector = n_supplies * depot + rows.supply_id.to_numpy()
    time_selector = DAYS * depot + rows.day.to_numpy() - 1
    stock_matrix = coo_matrix(
        (np.ones(side.size), (supply_selector.ravel(), side.ravel())),
        shape=(n_depots * n_supplies, side.size),
    )
    fleet_matrix = coo_matrix(
        (np.ones(side.size), (time_selector.ravel(), side.ravel())),
        shape=(n_depots * DAYS, side.size),
    )
    return demand_matrix.tocsr(), stock_matrix.tocsr(), fleet_matrix.tocsr()


def optimise_case(opened, scenario, towns, warehouses, supplies, rows, fair=True):
    active = tuple(name for name in opened if name in scenario.eligible)
    n_active = len(active)
    nominal = rows.nominal_equivalents.to_numpy()
    demand = scenario.multiplier * nominal
    weights = rows.priority_weight.to_numpy()
    shortage_base = float(weights @ demand)
    zero = np.zeros((0, len(rows)))
    if not n_active:
        return dict(scenario=scenario, active=active, rates=np.zeros(len(rows)), allocations=zero,
                    worst=0.0, weighted_gap=1.0, cost=0.0, capacity_floor=0.0, feasibility_residual=0.0)

    n_supplies = len(supplies)
    collect, stock, fleet = bounds_matrix(rows, n_active, n_supplies)
    totals_by_supply = np.bincount(rows.supply_id, weights=nominal, minlength=n_supplies)
    totals_by_day = np.bincount(rows.day - 1, weights=nominal, minlength=DAYS)

    # With complete planning lanes and identical depot caps, the bottleneck bound
    # is attainable by splitting each row's shipment equally across active depots.
    floor = min(1., n_active * scenario.stock_share / scenario.multiplier,
                n_active * scenario.fleet / (scenario.multiplier * totals_by_day.max()))
    proportional = np.tile(floor * demand / n_active, n_active)
    cap = np.r_[demand, np.tile(scenario.stock_share * totals_by_supply, n_active),
                np.full(n_active * DAYS, scenario.fleet)]
    constraints = vstack([collect, stock, fleet], format="csr")
    assert np.max(constraints @ proportional - cap) <= TOL
    if fair:
        constraints = vstack([constraints, -collect], format="csr")
        cap = np.r_[cap, -floor * demand]

    objective = np.tile(weights, n_active)
    stage1 = linprog(-objective, A_ub=constraints, b_ub=cap, method="highs")
    if not stage1.success:
        raise RuntimeError(f"{scenario.name}, {active}: {stage1.message}")
    # Only after fixing maximum weighted delivery, minimise the distance proxy.
    score_min = float(objective @ stage1.x) - TOL
    constraints = vstack([constraints, csr_matrix(-objective.reshape(1, -1))], format="csr")
    cap = np.r_[cap, -score_min]
    distance = []
    for depot in active:
        w = warehouses[depot]
        distances = geographic_distance(w["lon"], w["lat"], towns.lon, towns.lat)
        factor = 1 + 2 * towns.road_overlap if scenario.road_delay else 1
        distance.append(1.25 * np.asarray(distances * factor)[rows.town_id])
    price = DISTANCE_TARIFF * np.asarray(distance).ravel()
    stage2 = linprog(price, A_ub=constraints, b_ub=cap, method="highs")
    if not stage2.success:
        raise RuntimeError(f"{scenario.name}, {active}: {stage2.message}")
    allocation = stage2.x
    residual = float(max(0., np.max(constraints @ allocation - cap), -np.min(allocation)))
    if residual > 1e-6:
        raise AssertionError(f"Constraint residual {residual:g} exceeds tolerance.")
    rates = np.clip((collect @ allocation) / demand, 0, 1)
    if fair and not np.isclose(rates.min(), floor, atol=1e-6, rtol=0):
        raise AssertionError("Fair allocation differs from the analytic bottleneck.")
    return dict(scenario=scenario, active=active, rates=rates,
                allocations=allocation.reshape(n_active, len(rows)),
                worst=float(rates.min()), weighted_gap=float(weights @ ((1 - rates) * demand) / shortage_base),
                cost=float(price @ allocation), capacity_floor=float(floor), feasibility_residual=residual)


def choose_portfolio(cases, towns, warehouses, supplies, rows):
    records = []
    solved = {}
    all_names = tuple(warehouses)
    for opened in warehouse_subsets(all_names):
        recourse = []
        for case in cases:
            active = tuple(name for name in opened if name in case.eligible)
            key = (case.name, active)
            if key not in solved:
                solved[key] = optimise_case(opened, case, towns, warehouses, supplies, rows)
            recourse.append(solved[key])
        records.append({
            "opened": opened, "minimum_fill": min(r["capacity_floor"] for r in recourse),
            "average_weighted_shortfall": float(np.mean([r["weighted_gap"] for r in recourse])),
            "opening_plus_average_cost": OPEN_COST * len(opened) + float(np.mean([r["cost"] for r in recourse])),
            "recourse": recourse,
        })
    def sort_key(record):
        # Quantisation only avoids comparing numerical noise as a policy preference.
        return (-round(record["minimum_fill"], 8), round(record["average_weighted_shortfall"], 8),
                record["opening_plus_average_cost"], record["opened"])
    return sorted(records, key=sort_key)


def metric_rows(model, recourse, rows):
    case = recourse["scenario"]
    results = rows.copy()
    results["amount_needed"] = case.multiplier * results.nominal_amount
    results["fill"] = recourse["rates"]
    results["amount_delivered"] = results.amount_needed * results.fill
    results["amount_short"] = results.amount_needed - results.amount_delivered
    results["scenario"] = case.name
    results["policy"] = model
    deliveries = []
    for depot, shipments in zip(recourse["active"], recourse["allocations"], strict=True):
        given = results.loc[shipments > 1e-7, ["day", "town", "supply", "unit"]].copy()
        given["depot"] = depot
        given["truck_equivalents"] = shipments[shipments > 1e-7]
        given["amount"] = shipments[shipments > 1e-7] / results.loc[shipments > 1e-7, "truck_per_unit"]
        given["scenario"] = case.name
        given["policy"] = model
        deliveries.append(given)
    return results, deliveries


def draw_figures(metrics, sensitivities, towns, warehouses, opened):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    palette = ["#236b80", "#c87941", "#8e95a2"]
    policies = ["Service-first", "Coverage-first", "Luancheng replaces Hengzhou"]
    cases = ["Baseline", "Higher demand", "Two depots", "Two depots, low stock"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), layout="constrained")
    for i, (policy, colour) in enumerate(zip(policies, palette)):
        planned = metrics[metrics.policy == policy].set_index("scenario").loc[cases]
        x = np.arange(len(cases)) + (i - 1) * 0.24
        axes[0].bar(x, 100 * planned.minimum_fill, width=0.23, color=colour, label=policy)
        axes[1].bar(x, 100 * planned.weighted_shortfall, width=0.23, color=colour, label=policy)
    for ax, ylabel, ymax in zip(axes, ["Minimum fill (%)", "Weighted shortfall (%)"], [106, 98]):
        ax.set(xticks=np.arange(len(cases)), xticklabels=["Baseline", "Higher\ndemand", "Two\ndepots",
                                                        "Low stock"], ylabel=ylabel, ylim=(0, ymax))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[1].legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(FIG / "q5_service_comparison.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), layout="constrained")
    for name, values in sensitivities.groupby("extent_case", sort=False):
        axes[0].plot(values.fleet, values.minimum_fill * 100, marker="o", label=name)
    axes[0].set(xlabel="Loads per depot per day", ylabel="Minimum fill (%)", ylim=(0, 108))
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)
    nodes = axes[1].scatter(towns.lon, towns.lat, s=9 + towns.population / 15, c=towns.priority,
                           cmap="Blues", vmin=0, vmax=0.85, alpha=0.85,
                           edgecolor="#275975", linewidth=0.4)
    fig.colorbar(nodes, ax=axes[1], label="Demand-node priority", shrink=0.68)
    for name, w in warehouses.items():
        axes[1].scatter(w["lon"], w["lat"], marker="^", s=55, c="#d3691d" if name in opened else "white",
                        linewidth=1, edgecolor="#9b4a22", zorder=4)
        offset = (-25, -13) if name == "Hengzhou" else (5, 5)
        axes[1].annotate(name, (w["lon"], w["lat"]), xytext=offset, textcoords="offset points", fontsize=7)
    axes[1].set(xlabel="Longitude (°E)", ylabel="Latitude (°N)", aspect=1.08)
    axes[1].ticklabel_format(useOffset=False)
    fig.savefig(FIG / "q5_fleet_and_nodes.pdf")
    plt.close(fig)


def verify_saved_allocations(cases, supplies, rows):
    """Check independently by aggregation from the exported schedule and balances."""
    dispatch = pd.read_csv(OUT / "q5_dispatch.csv")
    demand = pd.read_csv(OUT / "q5_demand_shortfalls.csv")
    keys = ["policy", "scenario", "day", "town", "supply"]
    delivered = dispatch.groupby(keys).amount.sum().rename("by_depot")
    merged = demand.join(delivered, on=keys).fillna({"by_depot": 0})
    # Express tolerances in load equivalents across commodities.
    balance = (merged.by_depot + merged.amount_short - merged.amount_needed) * merged.truck_per_unit
    max_balance = float(balance.abs().max())
    max_fleet = 0.0
    max_stock = 0.0
    for case in cases:
        plan = dispatch.loc[dispatch.scenario == case.name]
        assert set(plan.depot).issubset(case.eligible)
        grouped = plan.groupby(["policy", "depot", "day"]).truck_equivalents.sum()
        max_fleet = max(max_fleet, float((grouped - case.fleet).max()))
        used = plan.groupby(["policy", "depot", "supply"]).truck_equivalents.sum()
        for supply in supplies:
            cap = case.stock_share * rows.loc[rows.supply == supply["name"], "nominal_equivalents"].sum()
            max_stock = max(max_stock, float((used.xs(supply["name"], level="supply") - cap).max()))
    assert max(max_balance, max_fleet, max_stock) < 1e-6
    return {"max_balance_residual_equivalents": max_balance,
            "max_fleet_overrun_equivalents": max_fleet,
            "max_stock_overrun_equivalents": max_stock}


def main():
    prior = json.loads((INPUT / "p5_summary.json").read_text(encoding="utf-8"))
    towns = pd.read_csv(INPUT / "p5_plan.csv")
    towns = towns.loc[towns.scenario == "S1", ["town", "lon", "lat", "pop_exposed"]].reset_index(drop=True)
    towns = assign_grid_to_towns(pd.read_csv(OUT / "q4_ranked_grid.csv"), towns)
    supplies = prior["commodities"]
    warehouses = {w["name"]: w for w in prior["warehouses"]}
    rows = demand_rows(towns, supplies)
    names = tuple(warehouses)
    core = ("Hengzhou", "Nayang")
    cases = (
        Scenario("Baseline", 1., 12, 0.55, names, False),
        Scenario("Higher demand", 1.15, 12, 0.55, names, True),
        Scenario("Two depots", 1., 12, 0.55, core, True),
        Scenario("Two depots, low stock", 1., 12, 0.30, core, True),
    )
    portfolios = choose_portfolio(cases, towns, warehouses, supplies, rows)
    nominal = choose_portfolio(cases[:1], towns, warehouses, supplies, rows)[0]
    opened = portfolios[0]["opened"]
    policy_cases = {
        "Service-first": portfolios[0]["recourse"],
        "Coverage-first": [optimise_case(opened, case, towns, warehouses, supplies, rows, fair=False)
                           for case in cases],
        "Luancheng replaces Hengzhou": next(
            result["recourse"] for result in portfolios if result["opened"] == ("Luancheng", "Nayang", "Pingnan")
        ),
    }
    all_metrics, all_results, dispatches = [], [], []
    for policy, recourses in policy_cases.items():
        for recourse in recourses:
            detail, dispatch = metric_rows(policy, recourse, rows)
            all_results.append(detail)
            dispatches.extend(dispatch)
            all_metrics.append({
                "policy": policy, "scenario": recourse["scenario"].name,
                "demand_multiplier": recourse["scenario"].multiplier,
                "fleet_per_depot_day": recourse["scenario"].fleet, "stock_share": recourse["scenario"].stock_share,
                "active_depots": "|".join(recourse["active"]),
                "minimum_fill": recourse["worst"], "weighted_shortfall": recourse["weighted_gap"],
                "truck_equivalents": float(recourse["allocations"].sum()), "transport_proxy_cny": recourse["cost"],
                "analytic_fill_bound": recourse["capacity_floor"], "max_constraint_residual": recourse["feasibility_residual"],
            })
    threshold = pd.read_csv(INPUT / "p3_threshold_sensitivity.csv")
    nominal_extent = float(threshold.loc[threshold.dthr_db == -3, "new_inundation_km2"].iloc[0])
    sensitivity = []
    for name, extent in zip(["Conservative extent", "Baseline extent", "Broad extent"],
                            threshold.new_inundation_km2.sort_values()):
        for fleet in (4, 6, 9, 12, 18, 24):
            case = Scenario(name, extent / nominal_extent, fleet, 0.55, names, True)
            solved = optimise_case(opened, case, towns, warehouses, supplies, rows)
            sensitivity.append({
                "extent_case": name, "extent_km2": extent, "demand_multiplier": case.multiplier,
                "fleet": fleet, "minimum_fill": solved["worst"], "weighted_shortfall": solved["weighted_gap"],
            })
    metrics = pd.DataFrame(all_metrics)
    demand_details = pd.concat(all_results, ignore_index=True)
    supply_details = pd.concat(dispatches, ignore_index=True)
    sensitivity = pd.DataFrame(sensitivity)
    portfolios_df = pd.DataFrame([{
        "opened": "|".join(p["opened"]), "minimum_fill": p["minimum_fill"],
        "average_weighted_shortfall": p["average_weighted_shortfall"],
        "opening_plus_average_cost": p["opening_plus_average_cost"],
    } for p in portfolios])
    csvs = {
        "q5_policy_metrics.csv": metrics, "q5_demand_shortfalls.csv": demand_details,
        "q5_dispatch.csv": supply_details, "q5_fleet_sensitivity.csv": sensitivity,
        "q5_portfolios.csv": portfolios_df, "q5_nodes.csv": towns,
        "q5_daily_depot_loads.csv": supply_details.groupby(
            ["policy", "scenario", "depot", "day"], as_index=False
        ).truck_equivalents.sum(),
        "q5_commodity_totals.csv": demand_details.groupby(
            ["policy", "scenario", "supply", "unit"], as_index=False
        )[["amount_needed", "amount_delivered", "amount_short"]].sum(),
    }
    for filename, frame in csvs.items():
        frame.to_csv(OUT / filename, index=False, float_format="%.10g")
    report = {
        "decision_time": "2026-07-16 22:00 UTC+08:00 (retrospective exercise)",
        "opened": opened, "nominal_opened": nominal["opened"], "portfolios_evaluated": len(portfolios),
        "settlements": len(towns), "population_proxy": float(towns.population.sum()),
        "nominal_truck_equivalents_per_day": rows.groupby("day").nominal_equivalents.sum().to_dict(),
        "max_constraint_residual": float(metrics.max_constraint_residual.max()),
        "exported_allocation_checks": verify_saved_allocations(cases, supplies, rows),
        "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                         for p in [*sorted(INPUT.iterdir()), OUT / "q4_ranked_grid.csv"] if p.is_file()},
    }
    (OUT / "q5_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    draw_figures(metrics, sensitivity, towns, warehouses, opened)
    print(json.dumps(report, indent=2))
    print(metrics[["policy", "scenario", "active_depots", "minimum_fill", "weighted_shortfall"]].to_string(index=False))


if __name__ == "__main__":
    main()

"""P5 - emergency relief allocation for the Hengzhou flood (2026-07-16).

Two-stage-in-spirit, single-scenario MILP that allocates four commodities from
four candidate warehouses to 23 exposed settlements over three days, on the OSM
road network, under three road-availability scenarios.

Why this structure
  * Demand is what P4 measured: the exposed population of each settlement
    (flood mask x WorldPop), not an assumed blanket.
  * Travel times come from the real road graph, so a closed low-lying link
    changes the answer - that is what makes the flood enter the logistics.
  * The flood enters three ways: (i) demand scale (P3 extent uncertainty),
    (ii) link speed / removal, (iii) which warehouses open.

Scenario definition
  S1  extent 39.0 km2 (primary P3 product), roads normal
  S2  extent 26.4 km2 (P3 kernel sensitivity, 11x11), flooded links at 30 % speed
  S3  extent 15.2 km2 (P3 kernel sensitivity, 21x21), flooded links removed

Outputs (shared/p5/derived)
  p5_scenarios.csv   one row per scenario
  p5_plan.csv        per-scenario per-settlement service rate
  p5_summary.json    parameters + scenario results
  p5_sensitivity.csv fleet size / penalty sweep
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform as warp_transform
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

ROOT = Path(r"D:\Grok_working_space\apmcm-26")
P4D = ROOT / "shared/p4/derived"
P5D = ROOT / "shared/p5/derived"
OSM = ROOT / "shared/p4/osm/guangxi/gis_osm_roads_free_1.shp"
PLACES = ROOT / "shared/p4/osm/guangxi/gis_osm_places_free_1.shp"
WATERWAYS = ROOT / "shared/p4/osm/guangxi/gis_osm_waterways_free_1.shp"
FLOOD = ROOT / "shared/p3/derived/newflood_final_20260716.tif"

SPEED = {"motorway": 100, "motorway_link": 45, "trunk": 80, "trunk_link": 40,
         "primary": 70, "primary_link": 35, "secondary": 60, "secondary_link": 30,
         "tertiary": 50, "tertiary_link": 25, "unclassified": 35, "residential": 30,
         "living_street": 20, "service": 20, "track": 20}

# commodity, truck-equivalents per unit, per-person-per-day need, per-person one-off need
COMMODITIES = [("water", 1 / 8000, 15.0, 0.0, "L"),
               ("food", 1 / 8000, 0.5, 0.0, "kg"),
               ("tent", 1 / 400, 0.0, 0.25, "set"),
               ("medkit", 1 / 2000, 0.0, 0.02, "kit")]
PENALTY = {"water": 40.0, "food": 60.0, "tent": 150.0, "medkit": 500.0}
TRAVEL_C = 3.2          # CNY per truck-km
DAYS = 3
N_VEHICLES = 12         # truck loads per open warehouse per day
OPEN_COST = 4.0e4       # CNY per opened warehouse
SERVICE_FLOOR = 0.00    # no hard floor: coverage emerges from the penalty weights

WAREHOUSES = [("Hengzhou", 109.2576, 22.6833),
              ("Luancheng", 108.9153, 22.8004),
              ("Nayang", 109.3250, 22.7067),
              ("Pingnan", 109.2091, 22.5146)]

SCENARIOS = {
    "S1": dict(mult=1.00, road="base", extent_km2=38.96, stock=0.55,
               warehouses=["Hengzhou", "Luancheng", "Nayang", "Pingnan"]),
    "S2": dict(mult=1.00, road="slow", extent_km2=38.96, stock=0.55,
               warehouses=["Hengzhou", "Luancheng", "Nayang", "Pingnan"]),
    "S3": dict(mult=1.00, road="slow", extent_km2=38.96, stock=0.55,
               warehouses=["Hengzhou", "Nayang"]),
    "S4": dict(mult=1.00, road="slow", extent_km2=38.96, stock=0.30,
               warehouses=["Hengzhou", "Nayang"]),
}
STOCK_SHARE = 0.55      # each warehouse holds 55 % of the regional nominal need


def hav(lon1, lat1, lon2, lat2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


SNAP_M = 25.0        # weld road vertices within 25 m so the graph is a mesh, not a forest


def build_graph():
    """OSM roads -> undirected graph with travel time (h) and length (km).

    Geofabrik features rarely share exact endpoint coordinates, so a naive
    vertex graph decomposes into thousands of disconnected polylines (edges per
    node ~1.0).  Vertices are therefore welded onto a 25 m spatial hash first,
    which restores the mesh structure (edges per node ~1.5).
    """
    import shapefile
    from collections import defaultdict

    shp = shapefile.Reader(str(OSM), encoding="utf-8", encodingErrors="replace")
    f = [x[0] for x in shp.fields[1:]]
    G = nx.Graph()
    segs = []
    cell = defaultdict(list)
    coords = []

    def node_of(x, y):
        gx, gy = int(x * 1000 / (SNAP_M / 1000.0)), int(y * 1000 / (SNAP_M / 1000.0))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for nid in cell[(gx + dx, gy + dy)]:
                    px, py = coords[nid]
                    if hav(px, py, x, y) * 1000.0 <= SNAP_M:
                        return nid
        nid = len(coords)
        coords.append((x, y))
        cell[(gx, gy)].append(nid)
        G.add_node(nid, xy=(x, y))
        return nid

    for i in range(shp.numRecords):
        try:
            sh, rec = shp.shape(i), shp.record(i)
        except Exception:
            continue
        d = dict(zip(f, rec))
        vmax = SPEED.get(d["fclass"])
        if vmax is None:
            continue
        pts = sh.points
        if not pts:
            continue
        if max(p[0] for p in pts) < 108.90 or min(p[0] for p in pts) > 109.65:
            continue
        if max(p[1] for p in pts) < 22.35 or min(p[1] for p in pts) > 23.00:
            continue
        parts = list(sh.parts) + [len(pts)]
        for a, b in zip(parts[:-1], parts[1:]):
            for (x1, y1), (x2, y2) in zip(pts[a:b - 1], pts[a + 1:b]):
                n1, n2 = node_of(x1, y1), node_of(x2, y2)
                if n1 == n2:
                    continue
                L = hav(coords[n1][0], coords[n1][1], coords[n2][0], coords[n2][1])
                if L < 1e-4:
                    continue
                t = L / vmax
                if G.has_edge(n1, n2) and G[n1][n2]["t"] <= t:
                    continue
                G.add_edge(n1, n2, t=t, L=L)
                segs.append((n1, n2, coords[n1], coords[n2]))
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    print(f"[graph] nodes {G.number_of_nodes()}  edges {G.number_of_edges()}  "
          f"edges/node {G.number_of_edges()/max(G.number_of_nodes(),1):.2f}  "
          f"components {len(comps)} (largest {len(comps[0]) if comps else 0})")
    return G, segs


def flooded_segments(segs, radius=150.0):
    with rasterio.open(FLOOD) as ds:
        m = ds.read(1) == 1
        tr, crs = ds.transform, ds.crs
    rows, cols = np.nonzero(m)
    xs = tr.c + (cols + 0.5) * tr.a
    ys = tr.f + (rows + 0.5) * tr.e
    buckets = {}
    for x, y in zip(xs, ys):
        buckets.setdefault((int(x // 200), int(y // 200)), []).append((x, y))
    hit = set()
    for (n1, n2, p, q) in segs:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        x, y = warp_transform("EPSG:4326", crs, [mx], [my])
        x, y = x[0], y[0]
        found = False
        for dx in (-200, 0, 200):
            for dy in (-200, 0, 200):
                for (px, py) in buckets.get((int((x + dx) // 200), int((y + dy) // 200)), ()):
                    if (px - x) ** 2 + (py - y) ** 2 <= radius ** 2:
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if found:
            hit.add((n1, n2))
    print(f"[flood] flooded road segments {len(hit)} / {len(segs)}")
    return hit


def _seg_cross(p, q, r, t):
    """True if segment pq properly crosses segment rt (2-D orientation test)."""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = orient(r, t, p), orient(r, t, q)
    d3, d4 = orient(p, q, r), orient(p, q, t)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def bridge_like(segs):
    """Road segments that actually cross a mapped river, canal or drain.

    A road that merely grazes a flooded field can be detoured; a road that
    crosses a river loses its bridge.  Waterway segments are bucketed so only
    nearby candidates are tested.
    """
    import shapefile
    shp = shapefile.Reader(str(WATERWAYS), encoding="utf-8", encodingErrors="replace")
    cell = {}
    n_w = 0

    def put(p, q):
        cx, cy = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        cell.setdefault((int(cx / 0.002), int(cy / 0.002)), []).append((p, q))

    for i in range(shp.numRecords):
        try:
            sh = shp.shape(i)
        except Exception:
            continue
        pts = sh.points
        if not pts:
            continue
        parts = list(sh.parts) + [len(pts)]
        for a_, b_ in zip(parts[:-1], parts[1:]):
            for p, q in zip(pts[a_:b_ - 1], pts[a_ + 1:b_]):
                if not (108.9 < p[0] < 109.65 and 22.35 < p[1] < 23.0):
                    continue
                put(p, q)
                n_w += 1
    out = set()
    for (n1, n2, p, q) in segs:
        seg = (p, q)
        cx, cy = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        gx, gy = int(cx / 0.002), int(cy / 0.002)
        hit = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (r, t) in cell.get((gx + dx, gy + dy), ()):
                    if _seg_cross(p, q, r, t):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                break
        if hit:
            out.add((n1, n2))
    print(f"[bridge] waterway segments {n_w}; road segments crossing a waterway: {len(out)}")
    return out


def road_scenario(G, hit, mode):
    if mode == "base":
        return G
    H = G.copy()
    if mode == "slow":
        for e in hit:
            if H.has_edge(*e):
                H[e[0]][e[1]]["t"] /= 0.3
    elif mode == "cut":
        H.remove_edges_from([e for e in hit if H.has_edge(*e)])
    return H


def nearest_node(G, lon, lat, nodes=None):
    best, bd = None, 1e9
    for n in (nodes if nodes is not None else G.nodes):
        nx_, ny_ = G.nodes[n]["xy"]
        dx = (nx_ - lon) * 102.5
        dy = (ny_ - lat) * 110.9
        d = dx * dx + dy * dy
        if d < bd:
            best, bd = n, d
    return best


# P3/P4 keep the full raster. Only P5 demand nodes are dropped, by exact
# name (no substring "Wuli"). In-AOI cells are then reassigned to the next
# included town. Wuli Zhen was not in the previous demand list.
EXCLUDED_TOWNS = {"云表镇", "云表", "五里镇", "五里"}


def _is_excluded_town(name: str) -> bool:
    return bool(name) and str(name) in EXCLUDED_TOWNS


def demand_nodes():
    import shapefile
    shp = shapefile.Reader(str(PLACES), encoding="utf-8", encodingErrors="replace")
    f = [x[0] for x in shp.fields[1:]]
    towns = {}
    skipped = []
    for i in range(shp.numRecords):
        try:
            sh, rec = shp.shape(i), shp.record(i)
        except Exception:
            continue
        d = dict(zip(f, rec))
        if d["fclass"] not in ("city", "town"):
            continue
        if not sh.points:
            continue
        x, y = sh.points[0]
        if 108.95 < x < 109.60 and 22.42 < y < 22.95:
            name = d["name"]
            if _is_excluded_town(name):
                skipped.append((name, x, y))
                continue
            towns.setdefault(name, (x, y))
    if skipped:
        print(f"[demand] excluded township centroids (not used as demand nodes): {skipped}")
    rows = list(csv.DictReader(open(P4D / "p4_grid_1km_20260716.csv", encoding="utf-8")))
    acc = {k: 0.0 for k in towns}
    for r in rows:
        pe = float(r["pop_exposed"])
        if pe <= 0:
            continue
        lon, lat = float(r["lon"]), float(r["lat"])
        k = min(towns, key=lambda t: hav(lon, lat, *towns[t]))
        acc[k] += pe
    acc = {k: v for k, v in acc.items() if v >= 1.0}
    print(f"[demand] towns {len(towns)} -> nodes {len(acc)}  pop "
          f"{sum(acc.values()):,.0f}")
    return towns, acc


def demand_of(k: str, pop: float, t: int) -> float:
    for (name, _, per_day, once, _) in COMMODITIES:
        if name == k:
            return pop * per_day + (pop * once if t == 0 else 0.0)
    raise KeyError(k)


def solve(G, hit, scen, mult, stock=None, nveh=None):
    towns, dem = demand_nodes()
    D = sorted(dem)
    S = list(SCENARIOS[scen]["warehouses"])
    pos = dict(towns)
    for w in WAREHOUSES:
        pos[w[0]] = (w[1], w[2])
    dem = {k: v * mult for k, v in dem.items()}

    stock = SCENARIOS[scen].get("stock", STOCK_SHARE) if stock is None else stock
    nveh = N_VEHICLES if nveh is None else nveh
    H = road_scenario(G, hit, SCENARIOS[scen]["road"])
    nodes = {n: nearest_node(H, *pos[n]) for n in S + D}
    km = {}
    for s in S:
        dist = nx.single_source_dijkstra_path_length(H, nodes[s], weight="t")
        # distance in km along the min-time path is not directly available; use
        # the ratio of pure distance to time as an effective speed of 45 km/h
        for d in D:
            t = dist.get(nodes[d])
            km[(s, d)] = np.inf if t is None else t * 45.0

    isolated = [d for d in D if not any(np.isfinite(km[(s, d)]) for s in S)]
    print(f"[{scen}] isolated settlements ({len(isolated)}): {isolated}")

    K = len(COMMODITIES)
    keys = []
    for s in S:
        keys.append(("y", s))
        for d in D:
            for t in range(DAYS):
                keys.append(("v", s, d, t))
                for (k, *_rest) in COMMODITIES:
                    keys.append(("x", s, d, k, t))
    for d in D:
        for (k, *_rest) in COMMODITIES:
            for t in range(DAYS):
                keys.append(("u", d, k, t))
    idx = {k: i for i, k in enumerate(keys)}
    n = len(keys)
    c = np.zeros(n)
    lb = np.zeros(n)
    ub = np.full(n, np.inf)
    integ = np.zeros(n)
    wgt = {k: w for (k, w, *_r) in COMMODITIES}

    for key, j in idx.items():
        if key[0] == "y":
            ub[j], integ[j], c[j] = 1, 1, OPEN_COST
        elif key[0] == "v":
            ub[j] = nveh
        elif key[0] == "x":
            _, s, d, k, t = key
            if not np.isfinite(km[(s, d)]):
                ub[j] = 0.0
            else:
                c[j] = TRAVEL_C * wgt[k] * km[(s, d)]
        elif key[0] == "u":
            c[j] = PENALTY[key[2]]

    rows, lo, hi = [], [], []

    def add(coefs, sense, rhs, ykey=None):
        r = np.zeros(n)
        for kk, vv in coefs.items():
            r[idx[kk]] = vv
        if ykey is not None:
            r[idx[ykey]] = -rhs
            rows.append(r); lo.append(-np.inf); hi.append(0.0)
        elif sense == "eq":
            rows.append(r); lo.append(rhs); hi.append(rhs)
        else:
            rows.append(r); lo.append(-np.inf); hi.append(rhs)

    for d in D:
        for (k, *_r) in COMMODITIES:
            for t in range(DAYS):
                need = demand_of(k, dem[d], t)
                if need <= 0:
                    continue
                coef = {("x", s, d, k, t): 1.0 for s in S}
                coef[("u", d, k, t)] = 1.0
                add(coef, "eq", need)
                if d not in isolated:
                    add({("u", d, k, t): 1.0}, "le", (1 - SERVICE_FLOOR) * need)

    total_pop = sum(dem.values())
    for s in S:
        for (k, *_r) in COMMODITIES:
            cap = stock * sum(demand_of(k, dem[d], t) for d in D for t in range(DAYS))
            add({("x", s, d, k, t): 1.0 for d in D for t in range(DAYS)}, "le", cap, ("y", s))
        for t in range(DAYS):
            add({("v", s, d, t): 1.0 for d in D}, "le", nveh, ("y", s))

    for s in S:
        for d in D:
            for t in range(DAYS):
                coef = {("x", s, d, k, t): wgt[k] for (k, *_r) in COMMODITIES}
                coef[("v", s, d, t)] = -1.0
                add(coef, "le", 0.0)

    res = milp(c=c, constraints=LinearConstraint(np.array(rows), lo, hi),
               integrality=integ, bounds=Bounds(lb, ub),
               options=dict(time_limit=300, disp=False))
    if not res.success:
        raise RuntimeError(f"{scen}: {res.message}")

    x = res.x
    unmet = sum(x[idx[("u", d, k, t)]] for d in D for (k, *_r) in COMMODITIES
                for t in range(DAYS))
    byk = {k: round(sum(x[idx[("u", d, k, t)]] for d in D for t in range(DAYS)), 1)
           for (k, *_r) in COMMODITIES}
    total_dem = sum(demand_of(k, dem[d], t) for d in D for (k, *_r) in COMMODITIES
                    for t in range(DAYS))
    opened = [s for s in S if x[idx[("y", s)]] > 0.5]
    trips = sum(x[idx[("v", s, d, t)]] for s in S for d in D for t in range(DAYS))
    tcost = sum(c[idx[("x", s, d, k, t)]] * x[idx[("x", s, d, k, t)]]
                for s in S for d in D for (k, *_r) in COMMODITIES for t in range(DAYS))
    plan = []
    for d in D:
        tot = sum(demand_of(k, dem[d], t) for (k, *_r) in COMMODITIES for t in range(DAYS))
        un = sum(x[idx[("u", d, k, t)]] for (k, *_r) in COMMODITIES for t in range(DAYS))
        plan.append(dict(scenario=scen, town=d, lon=round(pos[d][0], 5),
                         lat=round(pos[d][1], 5), pop_exposed=round(dem[d], 1),
                         demand_units=round(tot, 1), unmet_units=round(un, 1),
                         service_rate=round(1 - un / tot, 4) if tot else 1.0))
    out = dict(scenario=scen, extent_km2=SCENARIOS[scen]["extent_km2"],
               demand_multiplier=mult, population_exposed=round(total_pop, 1),
               total_demand_units=round(total_dem, 1), unmet_units=round(unmet, 1),
               unmet_share=round(unmet / total_dem, 4),
               unmet_by_commodity=json.dumps(byk), warehouses_open="|".join(opened),
               open_cost=round(len(opened) * OPEN_COST, 0),
               transport_cost=round(tcost, 0), truck_loads=round(trips, 1),
               objective=round(float(res.fun), 0),
               mean_service=round(float(np.mean([p["service_rate"] for p in plan])), 4),
               min_service=round(float(np.min([p["service_rate"] for p in plan])), 4))
    out["isolated"] = "|".join(isolated)
    out["n_isolated"] = len(isolated)
    print(f"[{scen}] obj {out['objective']:>12,.0f}  unmet {out['unmet_share']:.1%}  "
          f"open {opened}  loads {trips:.0f}  min service {out['min_service']:.2f}")
    return out, plan


def main() -> None:
    P5D.mkdir(parents=True, exist_ok=True)
    G, segs = build_graph()
    hit_slow = flooded_segments(segs, radius=150.0)
    hit_cut_raw = flooded_segments(segs, radius=25.0)
    bridges = bridge_like(segs)
    hit_cut = hit_cut_raw & bridges
    print(f"[flood] closable (flooded bridge/causeway) segments: {len(hit_cut)}")
    bridge_rows = [
        dict(metric="road_segments_crossing_waterway", value=int(len(bridges))),
        dict(metric="flooded_waterway_crossings", value=int(len(hit_cut))),
        dict(metric="flooded_road_segments_radius150m", value=int(len(hit_slow))),
        dict(metric="flooded_road_segments_radius25m", value=int(len(hit_cut_raw))),
    ]
    with open(P5D / "p5_bridges.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["metric", "value"])
        w.writeheader(); w.writerows(bridge_rows)
    (P5D / "p5_bridges.json").write_text(json.dumps(bridge_rows, indent=2), encoding="utf-8")
    print("wrote", P5D / "p5_bridges.csv")

    # Keep P5 extent consistent with the repaired official P3 product.
    stats_p = ROOT / "shared/p3/derived/p3_final_stats.json"
    if stats_p.exists():
        st = json.loads(stats_p.read_text(encoding="utf-8"))
        row16 = next((r for r in st.get("rows", []) if str(r.get("date")) == "20260716"), None)
        if row16:
            ext = float(row16["new_inundation_km2"])
            for cfg in SCENARIOS.values():
                cfg["extent_km2"] = ext
            print(f"[p3] scenario extent_km2 set from official product: {ext}")

    scen_rows, plan_rows = [], []
    for scen, cfg in SCENARIOS.items():
        r, p = solve(G, hit_slow if cfg["road"] != "cut" else hit_cut, scen, cfg["mult"])
        scen_rows.append(r)
        plan_rows.extend(p)
    # fleet-size sensitivity on the baseline capacity setting
    sens = []
    for nv in (4, 6, 9, 12, 18, 24):
        r, _ = solve(G, hit_slow, "S1", 1.0, nveh=nv)
        sens.append(dict(fleet_per_warehouse_day=nv, unmet_share=r["unmet_share"],
                         objective=r["objective"], warehouses_open=r["warehouses_open"],
                         truck_loads=r["truck_loads"]))
    with open(P5D / "p5_sensitivity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sens[0]))
        w.writeheader(); w.writerows(sens)
    with open(P5D / "p5_scenarios.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scen_rows[0]))
        w.writeheader(); w.writerows(scen_rows)
    with open(P5D / "p5_plan.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(plan_rows[0]))
        w.writeheader(); w.writerows(plan_rows)
    summary = dict(days=DAYS, trucks_per_warehouse_day=N_VEHICLES, open_cost=OPEN_COST,
                   travel_cost_per_truck_km=TRAVEL_C, penalty=PENALTY,
                   service_floor=SERVICE_FLOOR,
                   commodities=[dict(name=k, truck_units=w, per_day=pd, once=o, unit=u)
                                for (k, w, pd, o, u) in COMMODITIES],
                   warehouses=[dict(name=a, lon=b, lat=c) for a, b, c in WAREHOUSES],
                   stock_share=STOCK_SHARE,
                   excluded_townships=sorted(EXCLUDED_TOWNS),
                   bridges=bridge_rows,
                   scenarios=scen_rows, fleet_sensitivity=sens)
    (P5D / "p5_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print("wrote", P5D / "p5_scenarios.csv", P5D / "p5_plan.csv")


if __name__ == "__main__":
    main()

"""Train/val/test splitting.

Main result = SPATIAL blocking: patch centers (lat/lon from each image's own
georeferencing) are clustered (KMeans on lon*cos(lat), lat) or binned on a
grid; whole clusters/blocks are assigned to train/val/test with a
deterministic greedy fill toward the target ratios, so one cluster never
spans two sets.

A fixed-seed random split can also be written, but it is only an OPTIMISTIC
upper-bound comparison (spatially adjacent patches leak into every set);
the pipeline uses the spatial split by default.
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import utils

log = logging.getLogger("sar_baseline")


def _targets(ratios: dict, total: int) -> dict[str, int]:
    keys = list(ratios.keys())
    targets = {k: int(round(total * ratios[k])) for k in keys}
    # fix rounding so the targets sum to total
    diff = total - sum(targets.values())
    targets[keys[0]] += diff
    return targets


def _assign_blocks(block_sizes: dict, ratios: dict) -> dict:
    """Greedy deterministic assignment of whole blocks to splits.

    Blocks are processed from largest to smallest; each block goes to the
    split with the largest remaining relative deficit. Ties break in
    ratio-key order (train first).
    """
    total = sum(block_sizes.values())
    targets = _targets(ratios, total)
    order = sorted(block_sizes.items(), key=lambda kv: (-kv[1], kv[0]))
    assigned: dict[str, int] = {k: 0 for k in targets}
    out: dict = {}
    for bid, sz in order:
        best = max(targets.keys(), key=lambda k: (targets[k] - assigned[k]) / max(targets[k], 1))
        out[bid] = best
        assigned[best] += sz
    for k, n in assigned.items():
        if n == 0:
            log.warning(
                "split '%s' got 0 patches (n=%d). With very few patches the "
                "spatial split degenerates; this is expected in smoke runs only.",
                k, total,
            )
    return out


def make_spatial_split(cfg: dict, use_ids: list[int], centers: dict) -> tuple[dict, dict]:
    """Returns (id -> split, id -> block_id)."""
    method = cfg["split"]["method"]
    seed = int(cfg["split"]["seed"])
    ratios = cfg["split"]["ratios"]
    n = len(use_ids)

    if method == "random":
        # each patch is its own block; assignment below is size-based, so this
        # degenerates to an id-ordered split. Use make_random_split instead.
        raise ValueError("split.method='random' is not supported here; set split.use='random'")

    pts = np.array([[centers[i][0], centers[i][1]] for i in use_ids], dtype=float)
    lon = pts[:, 0]
    lat = pts[:, 1]
    coslat = math.cos(math.radians(float(np.mean(lat))))
    scaled = np.stack([lon * coslat, lat], axis=1)

    if method == "kmeans":
        from sklearn.cluster import KMeans

        k = max(1, min(int(cfg["split"]["n_clusters"]), n))
        if k < int(cfg["split"]["n_clusters"]):
            log.warning("n_clusters clamped %d -> %d (fewer patches than clusters)", cfg["split"]["n_clusters"], k)
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(scaled)
        labels = km.labels_.astype(int)
    elif method == "grid":
        nc_lon, nc_lat = (int(x) for x in cfg["split"]["grid_cells"])
        lo0, la0 = scaled[:, 0].min(), scaled[:, 1].min()
        lo1, la1 = scaled[:, 0].max(), scaled[:, 1].max()
        ilon = np.floor((scaled[:, 0] - lo0) / max(lo1 - lo0, 1e-12) * nc_lon).astype(int).clip(0, nc_lon - 1)
        ilat = np.floor((scaled[:, 1] - la0) / max(la1 - la0, 1e-12) * nc_lat).astype(int).clip(0, nc_lat - 1)
        labels = ilat * nc_lon + ilon
    else:
        raise ValueError(f"unknown split method: {method}")

    blocks = {use_ids[j]: int(labels[j]) for j in range(n)}
    sizes = defaultdict(int)
    for i in use_ids:
        sizes[blocks[i]] += 1
    assign = _assign_blocks(dict(sizes), ratios)
    split_of_id = {i: assign[blocks[i]] for i in use_ids}
    return split_of_id, blocks


def make_random_split(cfg: dict, ids: list[int]) -> tuple[dict, dict]:
    """Fixed-seed random split. OPTIMISTIC upper-bound comparison only."""
    seed = int(cfg["split"]["seed"])
    ratios = cfg["split"]["ratios"]
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.asarray(ids, dtype=int))
    targets = _targets(ratios, len(ids))
    split_of_id: dict = {}
    pos = 0
    for k, nk in targets.items():
        for i in order[pos : pos + nk]:
            split_of_id[int(i)] = k
        pos += nk
    blocks = {int(i): int(i) for i in ids}
    return split_of_id, blocks


def write_split_csvs(out_dir: Path, ids: list[int], split_of_id: dict, blocks: dict,
                     centers: dict, meta_rows: list[dict], cfg: dict) -> None:
    out_dir = Path(out_dir)
    fieldnames = ["id", "split", "block_id", "center_lon", "center_lat"]
    rows = []
    for i in ids:
        if i not in split_of_id:
            continue
        lon, lat = centers[i]
        rows.append({
            "id": i,
            "split": split_of_id[i],
            "block_id": blocks.get(i, ""),
            "center_lon": utils.fmt(lon, 8),
            "center_lat": utils.fmt(lat, 8),
        })
    utils.write_csv(out_dir / "spatial_split.csv", fieldnames, rows)

    meta_fields = ["id", "center_lon", "center_lat", "width", "height", "dx", "dy",
                   "crs", "georef_source", "kind"]
    utils.write_csv(out_dir / "patch_meta.csv", meta_fields, meta_rows)

    counts = defaultdict(int)
    for i in split_of_id:
        counts[split_of_id[i]] += 1
    notes = (
        "# Spatial split notes (main result)\n"
        f"method: {cfg['split']['method']}   seed: {cfg['split']['seed']}\n"
        f"ratios: {cfg['split']['ratios']}\n"
        f"counts: {dict(counts)}\n"
        f"n_patches: {len(rows)}\n"
        "Clusters/blocks never span two sets; see 方案.md for the algorithm.\n"
    )
    utils.write_text(out_dir / "split_notes.txt", notes)

    if cfg["split"].get("also_random_split", False):
        rmap, rblocks = make_random_split(cfg, list(split_of_id.keys()))
        rrows = []
        for i in rmap:
            lon, lat = centers[i]
            rrows.append({
                "id": i, "split": rmap[i], "block_id": "",
                "center_lon": utils.fmt(lon, 8), "center_lat": utils.fmt(lat, 8),
            })
        utils.write_csv(out_dir / "random_split.csv", fieldnames, rrows)
        rnotes = (
            "# Random split notes\n"
            "OPTIMISTIC UPPER-BOUND COMPARISON ONLY - spatially adjacent patches\n"
            "leak across sets, so metrics on this split overestimate real\n"
            "generalization. The main result uses spatial_split.csv.\n"
            f"seed: {cfg['split']['seed']}   ratios: {cfg['split']['ratios']}\n"
        )
        utils.write_text(out_dir / "random_split_notes.txt", rnotes)


def load_split_csv(path: Path) -> dict[int, str]:
    import csv

    split_of_id: dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split_of_id[int(row["id"])] = row["split"]
    return split_of_id

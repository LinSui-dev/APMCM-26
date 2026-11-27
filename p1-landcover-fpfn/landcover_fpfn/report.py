"""Artifact writing for the land-cover FP/FN stratification.

Per split: summary CSV, per-patch x class CSV, optional cluster-map CSV (only
when the optical-KMeans fallback proxy is used) and a simple bar chart of
DeltaA per class (matplotlib is optional; skipped with a note when missing).
Plus run_info.json and NOT_OFFICIAL.txt at the run level.
"""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger("landcover_fpfn")


def write_split_artifacts(run_dir: Path, split_name: str, summary_rows: list[dict],
                          perpatch_rows: list[dict], cluster_rows: list[dict] | None,
                          proxy_used: str) -> None:
    from unet_fusion import utils

    utils.write_csv(run_dir / f"landcover_summary_{split_name}.csv",
                    ["split", "class", "class_label", "n_patches_with_pixels",
                     "n_pixels", "tp", "fp", "fn", "tn",
                     "precision", "recall", "iou",
                     "a_fp_km2", "a_fn_km2", "delta_a_km2", "share_abs_pct",
                     "nodata_pixels"],
                    summary_rows)
    utils.write_csv(run_dir / f"landcover_perpatch_{split_name}.csv",
                    ["id", "split", "is_known_anomaly", "anomaly_note",
                     "class", "class_label", "n_pixels",
                     "tp", "fp", "fn", "tn", "precision", "recall", "iou",
                     "a_fp_km2", "a_fn_km2", "delta_a_km2"],
                    perpatch_rows)
    if cluster_rows:
        utils.write_csv(run_dir / f"landcover_cluster_map_{split_name}.csv",
                        ["id", "split", "is_known_anomaly", "anomaly_note",
                         "dominant_cluster"],
                        cluster_rows)
    plot_delta_a(run_dir, split_name, summary_rows, proxy_used)


def plot_delta_a(run_dir: Path, split_name: str, summary_rows: list[dict],
                 proxy_used: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        log.warning("matplotlib not available - skipping the DeltaA bar chart")
        return

    rows = [r for r in summary_rows if r["class"] != "overall_valid_pixels"]
    keys = [r["class"] for r in rows]
    deltas = [r["delta_a_km2"] for r in rows]
    colors = ["#c44e52" if d > 0 else "#4c72b0" for d in deltas]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(keys)), deltas, color=colors)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k.replace("_", " ")[:16] for k in keys], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("DeltaA = A(FP) - A(FN)  [km2]")
    ax.set_title(f"split={split_name} | {proxy_used} | positive = over-estimation push")
    fig.tight_layout()
    fig.savefig(run_dir / f"landcover_delta_a_{split_name}.png", dpi=130)
    plt.close(fig)

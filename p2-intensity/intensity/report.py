"""Artifact writing for the P2 intensity pipeline.

Run level: thresholds.csv (level table) + threshold_calibration.csv (source,
n, degeneracy flags). Per graded split: grading CSV, transition matrix CSV,
transition summary CSV, sensitivity CSVs (long + summary), optional plots
(grade histogram with tau lines, transition heatmap). run_info.json and
NOT_OFFICIAL.txt are written by the entry script.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .calibrate import LEVEL_EN, LEVEL_ZH, LEVELS

log = logging.getLogger("intensity")


def write_thresholds(run_dir: Path, calib: dict) -> None:
    from unet_fusion import utils

    tau = calib["tau_pct"]
    a_lower = calib["a_lower_km2"]
    bounds = [(0.0, tau[0]), (tau[0], tau[1]), (tau[1], tau[2]), (tau[2], 100.0)]
    rows = []
    for i, (lo, hi) in enumerate(bounds):
        rows.append({
            "level_index": i,
            "level_key": LEVELS[i],
            "level_en": LEVEL_EN[LEVELS[i]],
            "level_zh": LEVEL_ZH[LEVELS[i]],
            "p_min_pct": round(lo, 6),
            "p_max_pct": round(hi, 6),
            "a_lower_km2": round(a_lower[i], 6) if a_lower is not None else "",
        })
    utils.write_csv(run_dir / "thresholds.csv",
                    ["level_index", "level_key", "level_en", "level_zh",
                     "p_min_pct", "p_max_pct", "a_lower_km2"], rows)
    utils.write_csv(run_dir / "threshold_calibration.csv",
                    ["key", "value"],
                    [{"key": k, "value": v} for k, v in calib["info"].items()])


def write_split_artifacts(run_dir: Path, split_name: str, rows: list[dict],
                          matrix: np.ndarray, trans_summary: dict,
                          shift_rows: list[dict], sens_summary: list[dict]) -> None:
    from unet_fusion import utils

    utils.write_csv(run_dir / f"grading_{split_name}.csv",
                    ["id", "split", "is_known_anomaly", "anomaly_note",
                     "a_true_km2", "a_study_true_km2", "p_true_pct",
                     "grade_true", "grade_true_name",
                     "a_pred_km2", "a_study_pred_km2", "p_pred_pct",
                     "grade_pred", "grade_pred_name",
                     "nearest_tau_pct", "dist_to_nearest_tau_pp", "is_critical",
                     "grade_changed"], rows)
    # transition matrix: rows = truth grade, cols = predicted grade
    trows = []
    for i in range(4):
        row = {"truth_grade": LEVELS[i]}
        for j in range(4):
            row[f"pred_{LEVELS[j]}"] = int(matrix[i, j])
        row["truth_total"] = int(matrix[i, :].sum())
        trows.append(row)
    utils.write_csv(run_dir / f"transition_{split_name}.csv",
                    ["truth_grade"] + [f"pred_{lv}" for lv in LEVELS] + ["truth_total"],
                    trows)
    utils.write_csv(run_dir / f"transition_summary_{split_name}.csv",
                    ["key", "value"],
                    [{"key": k, "value": v} for k, v in trans_summary.items()])
    utils.write_csv(run_dir / f"sensitivity_shifts_{split_name}.csv",
                    ["split", "scenario", "id",
                     "from_grade", "from_grade_name", "to_grade", "to_grade_name",
                     "p_orig_pct", "p_pert_pct", "a_orig_km2", "a_pert_km2"],
                    shift_rows)
    utils.write_csv(run_dir / f"sensitivity_summary_{split_name}.csv",
                    ["split", "scenario", "n_units",
                     "n_changed_vs_pred", "pct_changed_vs_pred",
                     "n_changed_vs_truth", "pct_changed_vs_truth"],
                    sens_summary)
    plot_histograms(run_dir, split_name, rows, LEVELS)
    plot_transition(run_dir, split_name, matrix)


def plot_histograms(run_dir: Path, split_name: str, rows: list[dict], levels) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        log.warning("matplotlib not available - skipping plots")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (key, title) in zip(axes, [("p_true_pct", "truth (label georef)"),
                                       ("p_pred_pct", "prediction (SAR georef)")]):
        vals = [r[key] for r in rows]
        ax.hist(vals, bins=min(30, max(5, len(vals) // 2)), color="#4c72b0", edgecolor="white")
        ax.set_title(f"{split_name}: {title}")
        ax.set_xlabel("p (%)")
        ax.set_ylabel("n patches")
    fig.tight_layout()
    fig.savefig(run_dir / f"grade_histogram_{split_name}.png", dpi=130)
    plt.close(fig)


def plot_transition(run_dir: Path, split_name: str, matrix: np.ndarray) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        log.warning("matplotlib not available - skipping plots")
        return
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_xticklabels(LEVELS, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels(LEVELS, fontsize=8)
    ax.set_xlabel("predicted grade")
    ax.set_ylabel("truth grade")
    ax.set_title(f"transition {split_name}")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(run_dir / f"transition_{split_name}.png", dpi=130)
    plt.close(fig)

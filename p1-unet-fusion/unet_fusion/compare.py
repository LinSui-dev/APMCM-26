"""Comparison table: concat model vs dual model vs the SAR threshold baseline.

Reads eval/test/summary_metrics.csv from the two U-Net run dirs and, if
readable, the baseline's summary CSV (config compare.baseline_summary_csv).
If the baseline CSV cannot be read, its column is left EMPTY and a note file
is written - numbers are never filled in from memory.

Output: outputs/compare_<ts>/comparison.csv (+ a printed markdown table).
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path

from . import utils

log = logging.getLogger("unet_fusion")

# (section, metric) rows of the headline table, in a sensible order.
MAIN_METRICS = [
    ("pixel", "n_patches"),
    ("pixel_pooled", "precision"),
    ("pixel_pooled", "recall"),
    ("pixel_pooled", "f1"),
    ("pixel_pooled", "iou"),
    ("pixel_pooled", "dice"),
    ("pixel_pooled", "accuracy"),
    ("pixel_macro", "f1"),
    ("pixel_macro", "iou"),
    ("pixel_macro_active", "f1"),
    ("pixel_macro_active", "iou"),
    ("boundary", "mean_boundary_f1"),
    ("area", "mean_signed_err_m2"),
    ("area", "mae_m2"),
    ("area", "rmse_m2"),
    ("area", "mae_km2"),
    ("area", "rmse_km2"),
    ("area", "mean_abs_rel_err"),
    ("area", "mean_rel_err"),
    ("area", "total_true_km2"),
    ("area", "total_pred_km2"),
    ("area", "total_rel_err"),
    ("area", "total_signed_err_km2"),
    ("area", "one_pixel_area_reference_m2"),
]


def read_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    out: dict = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row["section"], row["metric"])] = (row["value"], row.get("unit", ""))
    return out


def resolve_run_dir(cfg: dict, given: str) -> Path:
    """Accept a direct run-dir path, a run name resolved via
    outputs/<name>/last_run.txt, or a pointer file passed directly.
    Pointer files store the run-dir NAME (timestamp), anchored under
    outputs/<name>/ so copies of the folder stay portable."""
    base = Path(cfg["outputs"]["dir"])
    p = Path(given)
    if p.is_dir():
        return p
    if p.exists() and p.suffix == ".txt":
        content = p.read_text(encoding="utf-8").strip()
        return base / p.parent.name / content
    pointer = base / given / "last_run.txt"
    if pointer.exists():
        content = pointer.read_text(encoding="utf-8").strip()
        return base / given / content
    raise FileNotFoundError(
        f"cannot resolve run dir '{given}': not a directory and no pointer at {pointer}. "
        "Pass the full run-dir path or a run name that was trained with run_unet.py."
    )


def _label_of(run_dir: Path, given: str) -> str:
    if run_dir.parent.name in ("concat", "dual", "smoke") and run_dir.name[0].isdigit():
        return f"{run_dir.parent.name} ({run_dir.name})"
    return given


def run_compare(cfg: dict, args) -> int:
    dir_a = resolve_run_dir(cfg, args.a)
    dir_b = resolve_run_dir(cfg, args.b)
    sum_a = read_summary(dir_a / "eval" / "test" / "summary_metrics.csv")
    sum_b = read_summary(dir_b / "eval" / "test" / "summary_metrics.csv")
    if sum_a is None:
        raise FileNotFoundError(
            f"no eval/test/summary_metrics.csv in {dir_a} - evaluate the model on test first "
            "(python run_unet.py --config <cfg> evaluate)"
        )
    if sum_b is None:
        raise FileNotFoundError(
            f"no eval/test/summary_metrics.csv in {dir_b} - evaluate the model on test first"
        )

    baseline_csv = Path(args.baseline_csv) if args.baseline_csv else Path(cfg["compare"]["baseline_summary_csv"])
    sum_base = read_summary(baseline_csv)
    baseline_read_note = None
    if sum_base is None:
        baseline_read_note = (
            f"baseline summary CSV could not be read at {baseline_csv}; "
            "the baseline column is left blank (numbers are never filled from memory)."
        )
        log.warning(baseline_read_note)

    label_a, label_b = _label_of(dir_a, args.a), _label_of(dir_b, args.b)
    label_base = cfg["compare"]["baseline_label"] if sum_base is not None else (
        f"{cfg['compare']['baseline_label']} (NOT READ)")

    rows = []
    for section, metric in MAIN_METRICS:
        va, vb, vbase = "", "", ""
        unit = ""
        if sum_a is not None and (section, metric) in sum_a:
            va, unit = sum_a[(section, metric)]
        if sum_b is not None and (section, metric) in sum_b:
            vb = sum_b[(section, metric)][0]
        if sum_base is not None and (section, metric) in sum_base:
            vbase = sum_base[(section, metric)][0]
        rows.append({"section": section, "metric": metric, "unit": unit,
                     label_a: va, label_b: vb, label_base: vbase})

    out_dir = Path(args.out) if args.out else Path(cfg["outputs"]["dir"]) / f"compare_{utils.now_ts()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "comparison.csv"
    utils.write_csv(csv_path, ["section", "metric", "unit", label_a, label_b, label_base], rows)
    if baseline_read_note:
        utils.write_text(out_dir / "baseline_read_note.txt", baseline_read_note + "\n")
    utils.write_json(out_dir / "compare_info.json", {
        "model_a": label_a, "dir_a": str(dir_a),
        "model_b": label_b, "dir_b": str(dir_b),
        "baseline": label_base, "baseline_csv": str(baseline_csv),
        "baseline_read_ok": sum_base is not None,
        "note": baseline_read_note,
    })

    # print a compact markdown table
    print(f"\nComparison of TEST metrics (full split, official numbers)\n")
    print(f"| metric | {label_a} | {label_b} | {label_base} |")
    print("|---|---|---|---|")
    for r in rows:
        def _cell(v):
            if v == "":
                return "—"
            try:
                return f"{float(v):.4g}"
            except ValueError:
                return str(v)
        print(f"| {r['section']}.{r['metric']} | {_cell(r[label_a])} | {_cell(r[label_b])} | {_cell(r[label_base])} |")
    print(f"\nCSV written to {csv_path}")
    return 0

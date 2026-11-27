"""P1 stratified analysis: scene (Dongting / Poyang) x flood-fraction strata.

Produces the two tables the paper needs:
  * scene_strata_test.csv  - pooled + macro metrics per scene x label-fraction stratum
  * label_audit.csv        - per-scene label statistics used for the annotation audit

Reads the official concat UNet evaluation (per-patch metrics) and the full-cohort
label audit CSV, so nothing here recomputes a model score.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = r"D:\Grok_working_space\apmcm-26"
CONCAT = os.path.join(ROOT, "p1-unet-fusion", "outputs", "concat", "20261126_235633",
                      "eval", "test", "per_patch_metrics.csv")
COHORT = os.path.join(ROOT, "p1-sar-baseline", "outputs", "sar_label_all1000.csv")
META = os.path.join(ROOT, "p1-sar-baseline", "outputs", "run_20261126_180431", "split",
                    "patch_meta.csv")
OUT = os.path.join(ROOT, "analysis")
os.makedirs(OUT, exist_ok=True)

STRATA = [(0.0, 0.0, "0 %"), (0.0, 1.0, "(0, 1] %"), (1.0, 5.0, "(1, 5] %"),
          (5.0, 20.0, "(5, 20] %"), (20.0, 90.0, "(20, 90] %"), (90.0, 100.0, "(90, 100] %")]


def stratum(pct: float) -> str:
    for lo, hi, name in STRATA:
        if (pct > lo or (lo == 0.0 and pct >= 0.0 and name == "0 %" and pct == 0.0)) and pct <= hi:
            if name == "0 %" and pct == 0.0:
                return name
            if pct > lo:
                return name
    return "(90, 100] %"


def scene_of(lon: pd.Series) -> pd.Series:
    return np.where(lon < 115.0, "Dongting", "Poyang")


def pooled(g: pd.DataFrame) -> dict:
    tp, fp, fn = g["tp"].sum(), g["fp"].sum(), g["fn"].sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    iou = tp / (tp + fp + fn) if tp + fp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    t_area, p_area = g["true_area_m2"].sum(), g["pred_area_m2"].sum()
    return dict(
        n=len(g), tp_km2=tp * g["one_px_area_m2"].mean() / 1e6,
        fp_km2=fp * g["one_px_area_m2"].mean() / 1e6,
        fn_km2=fn * g["one_px_area_m2"].mean() / 1e6,
        pooled_precision=prec, pooled_recall=rec, pooled_f1=f1, pooled_iou=iou,
        macro_iou=g["iou"].mean(), macro_f1=g["f1"].mean(),
        boundary_f1=g["boundary_f1"].mean(),
        true_km2=t_area / 1e6, pred_km2=p_area / 1e6,
        area_bias=(p_area - t_area) / t_area if t_area else np.nan,
        mean_abs_rel_err=g["rel_err"].abs().mean(), median_abs_rel_err=g["rel_err"].abs().median(),
        mean_err_m2=g["err_m2"].mean(),
    )


def fmt(v: float, nd: int = 3) -> str:
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def main() -> None:
    df = pd.read_csv(CONCAT)
    df["scene"] = scene_of(df["center_lon"])
    df["stratum"] = df["true_frac_pct"].map(stratum)

    rows = []
    for scene in ["Dongting", "Poyang"]:
        for _, _, name in STRATA:
            g = df[(df["scene"] == scene) & (df["stratum"] == name)]
            if len(g) == 0:
                continue
            r = pooled(g)
            r.update(scene=scene, stratum=name)
            rows.append(r)
        r = pooled(df[df["scene"] == scene])
        r.update(scene=scene, stratum="all")
        rows.append(r)
    r = pooled(df)
    r.update(scene="all", stratum="all")
    rows.append(r)
    tab = pd.DataFrame(rows)[["scene", "stratum", "n", "true_km2", "pred_km2", "area_bias",
                              "pooled_precision", "pooled_recall", "pooled_iou", "macro_iou",
                              "boundary_f1", "mean_abs_rel_err", "median_abs_rel_err"]]
    tab.to_csv(os.path.join(OUT, "scene_strata_test.csv"), index=False)

    # ---- label audit over the full 1000-patch cohort
    co = pd.read_csv(COHORT)
    co = co.merge(pd.read_csv(META)[["id", "center_lon", "center_lat"]], on="id", how="left")
    co["scene"] = scene_of(co["center_lon"])
    co["frac_pct"] = co["frac"] * 100.0
    co["full_flood"] = co["frac_pct"] > 90.0
    co["empty"] = co["frac_pct"] == 0.0
    aud = []
    for scene in ["Dongting", "Poyang"]:
        g = co[co["scene"] == scene]
        aud.append(dict(
            scene=scene, n_patches=len(g), n_full_flood=int(g["full_flood"].sum()),
            n_empty=int(g["empty"].sum()),
            frac_mean=g["frac_pct"].mean(), frac_median=g["frac_pct"].median(),
            frac_p90=g["frac_pct"].quantile(0.90),
            flood_frac_mean_excl_full=g.loc[~g["full_flood"], "frac_pct"].mean(),
            sar_mean_all=g["sar_mean"].mean(),
            sar_mean_full_flood=g.loc[g["full_flood"], "sar_mean"].mean(),
            sar_mean_normal=g.loc[~g["full_flood"], "sar_mean"].mean(),
            dark_pixels_full_flood=g.loc[g["full_flood"], "ndark80"].mean(),
            dark_pixels_normal=g.loc[~g["full_flood"], "ndark80"].mean(),
            sar_in_minus_out_full_flood=(g.loc[g["full_flood"], "sar_in"] -
                                         g.loc[g["full_flood"], "sar_out"]).mean(),
        ))
    aud.append(dict(scene="all", n_patches=len(co), n_full_flood=int(co["full_flood"].sum()),
                    n_empty=int(co["empty"].sum()), frac_mean=co["frac_pct"].mean(),
                    frac_median=co["frac_pct"].median(), frac_p90=co["frac_pct"].quantile(0.90),
                    flood_frac_mean_excl_full=co.loc[~co["full_flood"], "frac_pct"].mean(),
                    sar_mean_all=co["sar_mean"].mean(),
                    sar_mean_full_flood=co.loc[co["full_flood"], "sar_mean"].mean(),
                    sar_mean_normal=co.loc[~co["full_flood"], "sar_mean"].mean(),
                    dark_pixels_full_flood=co.loc[co["full_flood"], "ndark80"].mean(),
                    dark_pixels_normal=co.loc[~co["full_flood"], "ndark80"].mean(),
                    sar_in_minus_out_full_flood=(co.loc[co["full_flood"], "sar_in"] -
                                                 co.loc[co["full_flood"], "sar_out"]).mean()))
    audit = pd.DataFrame(aud)
    audit.to_csv(os.path.join(OUT, "label_audit.csv"), index=False)

    # ---- markdown for the paper draft
    lines = ["# P1 stratified results (official concat UNet, test split, 156 patches)", "",
             "| scene | stratum (true flood %) | n | true km2 | pred km2 | area bias | "
             "pooled P | pooled R | pooled IoU | macro IoU | bF1 | mean |rel err| | median |rel err| |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["scene"], r["stratum"], int(r["n"]), fmt(r["true_km2"], 2), fmt(r["pred_km2"], 2),
            fmt(r["area_bias"]), fmt(r["pooled_precision"]), fmt(r["pooled_recall"]),
            fmt(r["pooled_iou"]), fmt(r["macro_iou"]), fmt(r["boundary_f1"]),
            fmt(r["mean_abs_rel_err"]), fmt(r["median_abs_rel_err"])))
    lines += ["", "# Label audit over the 1000-patch cohort", "",
              "| scene | patches | full-flood | empty | mean lab% | median lab% | p90 lab% | "
              "mean lab% excl full | SAR mean (all) | SAR mean (full) | SAR mean (rest) | "
              "dark frac (full) | dark frac (rest) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in audit.iterrows():
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["scene"], int(r["n_patches"]), int(r["n_full_flood"]), int(r["n_empty"]),
            fmt(r["frac_mean"], 2), fmt(r["frac_median"], 2), fmt(r["frac_p90"], 2),
            fmt(r["flood_frac_mean_excl_full"], 2), fmt(r["sar_mean_all"], 1),
            fmt(r["sar_mean_full_flood"], 1), fmt(r["sar_mean_normal"], 1),
            fmt(r["dark_pixels_full_flood"], 3), fmt(r["dark_pixels_normal"], 3)))
    with open(os.path.join(OUT, "scene_strata_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

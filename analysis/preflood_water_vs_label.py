"""Annotation-audit test: do the labels include *pre-existing* water?

Idea: the pre-disaster optical stack carries a NIR-like 4th channel in which open
water is strongly absorbed.  Pixels that are already water before the flood should
NOT be labelled "newly flooded" if the two scenes share one annotation convention.
Measuring P(label = 1 | pre-flood water) per scene therefore turns the "two
conventions" hypothesis into a number.

Outputs analysis/preflood_water_vs_label.csv (per patch) and
analysis/preflood_water_vs_label_summary.csv (per scene).
"""
from __future__ import annotations

import io
import os
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

ROOT = r"D:\Grok_working_space\apmcm-26"
SAR_ZIP = os.path.join(ROOT, "Problem A Dataset 1", "Problem A Dataset 1", "Dataset",
                       "post-disaster SAR images.zip")
LAB_ZIP = os.path.join(ROOT, "Problem A Dataset 1", "Problem A Dataset 1", "Dataset",
                       "label information.zip")
OPT_ZIP = os.path.join(ROOT, "Problem A Dataset 2", "Problem A Dataset 2", "Dataset",
                       "pre-disaster optical images.zip")
META = os.path.join(ROOT, "p1-sar-baseline", "outputs", "run_20261126_180431", "split",
                    "patch_meta.csv")
OUT = os.path.join(ROOT, "analysis")


def otsu(a: np.ndarray) -> float:
    hist, _ = np.histogram(a, bins=256, range=(0, 256))
    hist = hist.astype("float64")
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma[~np.isfinite(sigma)] = -1
    return float(np.argmax(sigma))


def index_zip(path: str) -> dict[int, str]:
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            base = os.path.basename(name)
            stem = base.rsplit(".", 1)[0]
            digits = "".join(ch for ch in stem if ch.isdigit())
            if len(digits) >= 4:
                out[int(digits[-4:])] = name
    return out


def main() -> None:
    meta = pd.read_csv(META)[["id", "center_lon"]]
    co = pd.read_csv(os.path.join(ROOT, "p1-sar-baseline", "outputs",
                                  "sar_label_all1000.csv"))[["id", "frac"]]
    meta = meta.merge(co, on="id", how="left")
    meta["scene"] = np.where(meta["center_lon"] < 115.0, "Dongting", "Poyang")

    labs, opts = index_zip(LAB_ZIP), index_zip(OPT_ZIP)
    rows = []
    with zipfile.ZipFile(LAB_ZIP) as zl, zipfile.ZipFile(OPT_ZIP) as zo:
        for _, r in meta.iterrows():
            i = int(r["id"])
            if i not in labs or i not in opts:
                continue
            lab = np.array(Image.open(io.BytesIO(zl.read(labs[i]))))
            lab = (lab > 0).astype("uint8")
            arr = np.array(Image.open(io.BytesIO(zo.read(opts[i]))).convert("RGBA"))
            nir = arr[..., 3].astype("float64")
            vis = arr[..., 2].astype("float64")   # the only other channel with real
            with np.errstate(divide="ignore", invalid="ignore"):
                ndwi = (vis - nir) / np.maximum(vis + nir, 1.0)
            nd8 = np.clip((ndwi + 1.0) * 127.5, 0, 255).astype("uint8")
            t8 = otsu(nd8)
            pre_water = nd8 >= t8
            # require a meaningful water class before trusting the split
            n_w = int(pre_water.sum())
            if n_w < 200:
                rows.append(dict(id=i, scene=r["scene"], label_frac=r["frac"],
                                 ndwi_threshold=float(t8), n_pre_water=n_w, water_hit=np.nan,
                                 land_hit=float(lab.mean()) if lab.size else np.nan))
                continue
            rows.append(dict(
                id=i, scene=r["scene"], label_frac=r["frac"], ndwi_threshold=float(t8), n_pre_water=n_w,
                water_hit=float(lab[pre_water].mean()), land_hit=float(lab[~pre_water].mean()),
                water_area_frac=float(n_w / lab.size)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "preflood_water_vs_label.csv"), index=False)

    s = df.dropna(subset=["water_hit"]).copy()
    s["enrichment"] = s["water_hit"] / s["land_hit"].replace(0, np.nan)
    summ = (s.groupby("scene")
              .agg(n=("id", "size"), pre_water_frac_mean=("water_area_frac", "mean"),
                   water_hit_mean=("water_hit", "mean"), water_hit_median=("water_hit", "median"),
                   land_hit_mean=("land_hit", "mean"), enrichment_median=("enrichment", "median"),
                   frac_patches_water_hit_gt_50=("water_hit", lambda x: float((x > 0.5).mean())))
              .reset_index())
    summ.to_csv(os.path.join(OUT, "preflood_water_vs_label_summary.csv"), index=False)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

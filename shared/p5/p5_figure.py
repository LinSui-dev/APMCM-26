"""P5 figures: (a) hazard-aware allocation map for S3, (b) fleet-size capacity threshold."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors
import numpy as np
import rasterio
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

ROOT = Path(r"D:\Grok_working_space\apmcm-26")
P5D = ROOT / "shared/p5/derived"
FLOOD = ROOT / "shared/p3/derived/newflood_final_20260716.tif"
PRE = ROOT / "shared/p3/derived/preflood_water.tif"
OUT = ROOT / "shared/p5/figures"

PINYIN = {"丰塘镇": "Fengtang", "乐民镇": "Lemin", "云表镇": "Yunbiao", "佛子镇": "Fozi",
          "南乡镇": "Nanxiang", "大岭乡": "Daling", "平南镇": "Pingnan", "平山镇": "Pingshan",
          "平马镇": "Pingma", "新福镇": "Xinfu", "校椅镇": "Xiaoyi", "沙坪镇": "Shaping",
          "灵城街道": "Lingcheng", "烟墩镇": "Yandun", "百合镇": "Baihe", "石塘镇": "Shitang",
          "莲塘镇": "Liantang", "陶圩镇": "Taoxu", "马山镇": "Mashan", "马岭镇": "Maling",
          "横州市": "Hengzhou", "横州镇": "Hengzhou", "那阳镇": "Nayang"}


def pinyin(name: str) -> str:
    return PINYIN.get(name, name)


def fig_map() -> None:
    with rasterio.open(FLOOD) as ds:
        fl = ds.read(1) == 1
        b, crs = ds.bounds, ds.crs
    with rasterio.open(PRE) as ds:
        pw = ds.read(1)
        pw = pw == 1
    from rasterio.warp import transform as wt
    lon0, lat0 = wt(crs, "EPSG:4326", [b.left], [b.top])
    lon1, lat1 = wt(crs, "EPSG:4326", [b.right], [b.bottom])
    ext = [lon0[0], lon1[0], lat1[0], lat0[0]]

    plan = list(csv.DictReader(open(P5D / "p5_plan.csv", encoding="utf-8")))
    summ = json.loads((P5D / "p5_summary.json").read_text(encoding="utf-8"))
    rows = [r for r in plan if r["scenario"] == "S3"]
    open_wh = next(s["warehouses_open"].split("|") for s in summ["scenarios"]
                   if s["scenario"] == "S3")

    fig, ax = plt.subplots(figsize=(9.6, 7.0))
    ax.imshow(np.where(pw, 1.0, np.nan), extent=ext,
              cmap=matplotlib.colors.ListedColormap(["#2f6fae"]), vmin=0, vmax=1,
              alpha=0.95, interpolation="nearest")
    ax.imshow(np.where(fl, 1.0, np.nan), extent=ext,
              cmap=matplotlib.colors.ListedColormap(["#e8590c"]), vmin=0, vmax=1,
              alpha=0.95, interpolation="nearest")

    pop = np.array([float(r["pop_exposed"]) for r in rows])
    serv = np.array([float(r["service_rate"]) for r in rows])
    size = 8 + 42 * np.sqrt(pop / pop.max())
    sc = ax.scatter([float(r["lon"]) for r in rows], [float(r["lat"]) for r in rows],
                    s=size, c=serv, cmap="RdYlGn", vmin=0, vmax=1,
                    edgecolors="black", linewidths=0.6, zorder=5)
    for r, s_, sv in zip(rows, size, serv):
        nm = pinyin(r["town"])
        ax.annotate(f"{nm} {sv * 100:.0f}%", (float(r["lon"]), float(r["lat"])),
                    textcoords="offset points", xytext=(0, -np.sqrt(s_) * 0.75 - 4),
                    fontsize=6.2, ha="center", color="#222222")

    for w in summ["warehouses"]:
        used = w["name"] in open_wh
        ax.scatter(w["lon"], w["lat"], marker="s", s=150, zorder=8,
                   c="#b00000" if used else "none",
                   edgecolors="#b00000" if used else "#777777", linewidths=1.6)
        ax.annotate(w["name"], (w["lon"], w["lat"]), textcoords="offset points",
                    xytext=(9, 5), fontsize=9, fontweight="bold",
                    color="#b00000" if used else "#777777", zorder=9)

    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("Scenario S3 (two warehouses, 12 trucks/day): settlement service rate", fontsize=10.5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.036, pad=0.02)
    cb.set_label("service rate (served / required)", fontsize=8.5)
    handles = [
        Line2D([], [], marker="s", linestyle="", color="#b00000", label="open warehouse"),
        Line2D([], [], marker="s", linestyle="", color="none", markeredgecolor="#777777",
               label="closed warehouse"),
        Line2D([], [], marker="o", linestyle="", color="#cccccc", markeredgecolor="black",
               label="settlement (area ∝ exposed population)"),
        plt.Rectangle((0, 0), 1, 1, color="orange", alpha=0.85, label="new inundation (38.96 km²)"),
        plt.Rectangle((0, 0), 1, 1, color="#4a90d9", alpha=0.7, label="pre-flood water"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=7.6, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT / "fig_p5_map.png", dpi=150)
    print("wrote", OUT / "fig_p5_map.png")


def fig_sensitivity() -> None:
    rows = list(csv.DictReader(open(P5D / "p5_sensitivity.csv", encoding="utf-8")))
    nv = [float(r["fleet_per_warehouse_day"]) for r in rows]
    um = [float(r["unmet_share"]) * 100 for r in rows]
    cost = [float(r["objective"]) for r in rows]

    fig, ax1 = plt.subplots(figsize=(7.4, 4.3))
    ax1.bar([str(int(v)) for v in nv], um, color=["#c0392b" if u > 1 else "#2e86c1" for u in um],
            width=0.6)
    for i, u in enumerate(um):
        ax1.annotate(f"{u:.1f}%", (i, u), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=8)
    ax1.set_xlabel("truck loadings per warehouse per day")
    ax1.set_ylabel("unmet demand (%)", color="#c0392b")
    ax1.set_ylim(0, 48)
    ax1.tick_params(axis="y", labelcolor="#c0392b")
    ax2 = ax1.twinx()
    ax2.plot([str(int(v)) for v in nv], cost, "o-", color="#1f4e79", lw=1.6, ms=5)
    ax2.set_ylabel("total objective (CNY)", color="#1f4e79")
    ax2.tick_params(axis="y", labelcolor="#1f4e79")
    ax2.set_ylim(0, 1.25e7)
    ax2.spines["right"].set_visible(True)
    ax1.axvspan(0.5, 2.5, color="grey", alpha=0.12)
    ax1.annotate("capacity threshold\n≈ 9 loadings/warehouse/day", xy=(3, 0), xytext=(2.55, 22),
                 fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.9, color="black"))
    ax1.set_title("Fleet-size sensitivity of the relief plan (scenario S1 demand, four warehouses)",
                  fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_p5_sensitivity.png", dpi=150)
    print("wrote", OUT / "fig_p5_sensitivity.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_map()
    fig_sensitivity()

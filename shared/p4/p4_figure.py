"""P4 figure: exposure of population, land cover and roads to the mapped inundation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"D:\Grok_working_space\apmcm-26")
P4D = ROOT / "shared/p4/derived"
OUT = ROOT / "shared/p4/figures"

CLASS_EN = {
    "tree": "Tree cover",
    "shrub": "Shrubland",
    "grass": "Grassland",
    "cropland": "Cropland",
    "builtup": "Built-up",
    "bare": "Bare / sparse",
    "water": "Water",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = json.loads((P4D / "p4_summary_20260716.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(P4D / "p4_grid_1km_20260716.csv", encoding="utf-8")))

    keys = [k for k in CLASS_EN if f"lc_{k}_km2" in s]
    area = np.array([s[f"lc_{k}_km2"] for k in keys])
    fl = np.array([s[f"lc_{k}_flooded_km2"] for k in keys])
    share = np.array([s[f"lc_{k}_flooded_share"] * 100 for k in keys])

    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.0))

    order = np.argsort(-fl)
    ax[0].barh([CLASS_EN[keys[i]] for i in order][::-1], fl[order][::-1], color="#c0392b")
    for j, i in enumerate(order[::-1]):
        ax[0].text(fl[i] + 0.3, j, f"{fl[i]:.1f}", va="center", fontsize=7.5)
    ax[0].set_xlabel("new inundation (km²)")
    ax[0].set_title("(a) Inundation by land-cover class", fontsize=9.5)
    ax[0].tick_params(labelsize=8)

    order2 = np.argsort(-share)
    ax[1].barh([CLASS_EN[keys[i]] for i in order2][::-1], share[order2][::-1], color="#2e86c1")
    for j, i in enumerate(order2[::-1]):
        ax[1].text(share[i] + 0.05, j, f"{share[i]:.2f}%", va="center", fontsize=7.5)
    ax[1].set_xlabel("share of the class that is inundated (%)")
    ax[1].set_title("(b) Within-class inundation rate", fontsize=9.5)
    ax[1].tick_params(labelsize=8)

    pop = np.array([float(r["pop_exposed"]) for r in rows])
    popall = np.array([float(r["pop"]) for r in rows])
    lon = np.array([float(r["lon"]) for r in rows])
    lat = np.array([float(r["lat"]) for r in rows])
    new = np.array([float(r["new_km2"]) for r in rows])
    dens = popall / np.maximum(np.array([float(r["area_km2"]) for r in rows]), 1e-6)
    ax[2].scatter(lon, lat, s=5, c=dens, cmap="Greys", vmin=0, vmax=np.percentile(dens, 99),
                  marker="s", alpha=0.9, edgecolors="none")
    m = pop > 0.5
    sc = ax[2].scatter(lon[m], lat[m], s=8 + 110 * pop[m] / pop.max(),
                       c=pop[m], cmap="Reds", norm=matplotlib.colors.LogNorm(vmin=1.0),
                       alpha=0.85, edgecolors="none")
    ax[2].set_xlabel("Longitude (°E)")
    ax[2].set_ylabel("Latitude (°N)")
    ax[2].set_title("(c) Exposed persons per 1 km cell", fontsize=9.5)
    ax[2].tick_params(labelsize=8)
    cb2 = fig.colorbar(sc, ax=ax[2], fraction=0.04, pad=0.02)
    cb2.set_label("persons exposed per cell", fontsize=7.5)
    cb2.ax.tick_params(labelsize=7)

    fig.suptitle("Exposure of population, land cover and transport to the 2026-07-16 inundation "
                 f"(AOI {s['aoi_km2']:.0f} km², inundated {s['new_inundation_km2']:.2f} km², "
                 f"exposed population {s['population_exposed']:.0f} of {s['population_aoi']:.0f})",
                 fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig_p4_exposure.png", dpi=150)
    print("wrote", OUT / "fig_p4_exposure.png")


if __name__ == "__main__":
    main()

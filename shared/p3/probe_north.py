"""Probe: is the northern strip (22.85-23.15 N) worth adding to the study area?

Reads S1 VV for 2026-06-27 and 2026-07-16 over the strip straight from the
Planetary Computer COGs, computes the multi-look backscatter change, and writes
a quick-look PNG.  Nothing large is cached on disk.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_CACHE_SIZE", "268435456")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "6")

import numpy as np
import rasterio
from rasterio.warp import transform as wtransform
from rasterio.windows import from_bounds

ROOT = os.path.dirname(os.path.abspath(__file__))
SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
AOI = dict(west=109.00, south=22.85, east=109.60, north=23.15)
CRS = "EPSG:32649"


def token() -> str:
    with urllib.request.urlopen(SAS_URL, timeout=60) as fh:
        return json.load(fh)["token"]


def bounds_utm():
    lons = [AOI["west"], AOI["east"], AOI["east"], AOI["west"]]
    lats = [AOI["south"], AOI["south"], AOI["north"], AOI["north"]]
    xs, ys = wtransform("EPSG:4326", CRS, lons, lats)
    return min(xs), min(ys), max(xs), max(ys)


def read_db(href: str):
    b = bounds_utm()
    with rasterio.open(href + "?" + token()) as ds:
        win = from_bounds(*b, ds.transform).round_offsets().round_lengths()
        p = ds.read(1, window=win, boundless=True, fill_value=np.nan).astype("float32")
        tr = ds.window_transform(win)
    p[p <= 0] = np.nan
    with np.errstate(invalid="ignore"):
        db = 10.0 * np.log10(p)
    return db, tr


def multilook(a, k=3):
    """mean of linear power over k x k (nan-aware)."""
    p = 10.0 ** (a / 10.0)
    pad = k // 2
    pp = np.pad(p, pad, mode="edge")
    acc = np.zeros_like(p)
    for dy in range(k):
        for dx in range(k):
            acc += pp[dy:dy + p.shape[0], dx:dx + p.shape[1]]
    return 10.0 * np.log10(acc / (k * k))


def main() -> None:
    feats = json.load(open(os.path.join(ROOT, "stac", "r.json"), encoding="utf-8"))["features"]
    href = {d: next(f for f in feats if d in f["id"])["assets"]["vv"]["href"]
            for d in ("20260627", "20260716")}
    t0 = time.time()
    pre, tr = read_db(href["20260627"])
    print(f"pre  {pre.shape} in {time.time()-t0:.0f}s")
    t0 = time.time()
    post, _ = read_db(href["20260716"])
    print(f"post {post.shape} in {time.time()-t0:.0f}s")
    pre_ml, post_ml = multilook(pre), multilook(post)
    d = post_ml - pre_ml
    ok = np.isfinite(d)
    print(f"valid {ok.mean():.3f}  pre p10/50/90 = "
          f"{np.nanpercentile(pre_ml, [10, 50, 90]).round(1)}  "
          f"post = {np.nanpercentile(post_ml, [10, 50, 90]).round(1)}")
    for thr in (-2.0, -3.0, -3.5):
        print(f"  frac delta<={thr} dB: {np.nanmean(d <= thr):.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
    ax[0].imshow(np.clip((pre_ml + 22) / 25, 0, 1), cmap="gray")
    ax[0].set_title("S1 VV 2026-06-27 (dB stretched)")
    ax[1].imshow(np.clip((post_ml + 22) / 25, 0, 1), cmap="gray")
    ax[1].set_title("S1 VV 2026-07-16")
    im = ax[2].imshow(np.clip(d, -6, 2), cmap="RdBu", vmin=-6, vmax=2)
    ax[2].set_title("change post-pre (dB), blue = darker")
    plt.colorbar(im, ax=ax[2], fraction=0.03)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("Northern strip 22.85-23.15 N, 109.00-109.60 E (Yunbiao / Wuli)")
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "fig_probe_north.png")
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()

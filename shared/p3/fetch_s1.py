"""Download Sentinel-1 RTC (Planetary Computer) windows over the Hengzhou study area.

Reads the AOI window straight out of the remote Cloud-Optimised GeoTIFF (range
requests), converts linear power to dB, and writes a local GeoTIFF in the same
EPSG:32649 grid.  Idempotent: existing outputs are skipped.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_CACHE_SIZE", "268435456")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "6")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform as wtransform
from rasterio.windows import from_bounds

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "s1_rtc")
STAC = os.path.join(ROOT, "stac")
SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"

# Hengzhou (横州) study area, WGS84; covers 云表镇 / 镇龙乡 / 六蓝水库 / 云表水库
AOI = dict(west=109.00, south=22.45, east=109.55, north=22.90)
CRS = "EPSG:32649"
LABELS = {"20260627": "pre-flood baseline (27 Jun)", "20260704": "event onset (4 Jul)",
          "20260716": "post-flood (16 Jul)"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def token() -> str:
    with urllib.request.urlopen(SAS_URL, timeout=60) as fh:
        return json.load(fh)["token"]


def aoi_bounds():
    lons = [AOI["west"], AOI["east"], AOI["east"], AOI["west"]]
    lats = [AOI["south"], AOI["south"], AOI["north"], AOI["north"]]
    xs, ys = wtransform("EPSG:4326", CRS, lons, lats)
    return min(xs), min(ys), max(xs), max(ys)


def fetch(href: str, dst: str, band_name: str) -> dict:
    b = aoi_bounds()
    for attempt in range(4):
        try:
            t0 = time.time()
            with rasterio.open(href + "?" + token()) as ds:
                win = from_bounds(*b, ds.transform).round_offsets().round_lengths()
                power = ds.read(1, window=win, boundless=True, fill_value=np.nan)
                prof = ds.profile.copy()
                prof.update(driver="GTiff", width=int(win.width), height=int(win.height),
                            transform=ds.window_transform(win), count=1, dtype="float32",
                            nodata=np.nan, compress="deflate", predictor=3, tiled=True,
                            blockxsize=256, blockysize=256, crs=ds.crs)
            power = power.astype("float32")
            power[power <= 0] = np.nan
            db = (10.0 * np.log10(power)).astype("float32")
            db[~np.isfinite(db)] = np.nan
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = dst + ".part"
            with rasterio.open(tmp, "w", **prof) as out:
                out.write(db, 1)
            os.replace(tmp, dst)
            v = db[np.isfinite(db)]
            log(f"  {band_name} ok in {time.time() - t0:.0f}s  shape={db.shape}  "
                f"dB p1/p50/p99={np.percentile(v, 1):.1f}/{np.percentile(v, 50):.1f}/"
                f"{np.percentile(v, 99):.1f}  valid={v.size / db.size:.3f}")
            return dict(band=band_name, path=os.path.relpath(dst, ROOT), shape=list(db.shape),
                        p1=float(np.percentile(v, 1)), p50=float(np.percentile(v, 50)),
                        p99=float(np.percentile(v, 99)), valid_frac=float(v.size / db.size))
        except Exception as exc:  # noqa: BLE001
            log(f"  {band_name} attempt {attempt + 1} failed: {type(exc).__name__}: {str(exc)[:200]}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed: {band_name}")


def main() -> int:
    with open(os.path.join(STAC, "r.json"), encoding="utf-8") as fh:
        feats = json.load(fh)["features"]
    wants = sys.argv[1:] or ["20260704", "20260716", "20260627"]
    manifest = {}
    for date in wants:
        f = next(x for x in feats if date in x["id"])
        log(f"{date} {f['id']}  ({LABELS.get(date, '')})")
        rec = dict(id=f["id"], collection=f.get("collection"), datetime=f["properties"]["datetime"],
                   bbox=f["bbox"], label=LABELS.get(date), bands={})
        for key, band_name in (("vv", "VV"), ("vh", "VH")):
            dst = os.path.join(OUT, date, f"{band_name}_{date}_10m_dB.tif")
            if os.path.exists(dst):
                log(f"  {band_name} exists, skip")
                rec["bands"][band_name] = dict(path=os.path.relpath(dst, ROOT), cached=True)
                continue
            rec["bands"][band_name] = fetch(f["assets"][key]["href"], dst, band_name)
        manifest[date] = rec
        with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(aoi=AOI, crs=CRS, aoi_bounds_utm=list(aoi_bounds()),
                           scenes=manifest), fh, indent=2, ensure_ascii=False)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

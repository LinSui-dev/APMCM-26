"""Download a pre-disaster Sentinel-2 L2A reference composite over the Hengzhou study area.

Several MGRS granules of the same acquisition are needed because the AOI crosses
tile boundaries, so each 10 m band is resampled onto one common EPSG:32649 grid
and mosaicked.  A validity mask and the SCL (scene-classification) layer are kept
so that residual cloud can be masked later.  Idempotent per date.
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
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform as wtransform
from rasterio.windows import from_bounds

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "s2_l2a")
STAC = os.path.join(ROOT, "stac")
SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
AOI = dict(west=109.00, south=22.45, east=109.55, north=22.90)
CRS = "EPSG:32649"
RES = 10.0
BANDS = ["B02", "B03", "B04", "B08", "SCL"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def token() -> str:
    last = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(SAS_URL, timeout=60) as fh:
                return json.load(fh)["token"]
        except Exception as exc:  # noqa: BLE001
            last = exc
            log(f"  token attempt {attempt + 1} failed: {type(exc).__name__}")
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"SAS token unavailable: {last}")


def target_grid():
    lons = [AOI["west"], AOI["east"], AOI["east"], AOI["west"]]
    lats = [AOI["south"], AOI["south"], AOI["north"], AOI["north"]]
    xs, ys = wtransform("EPSG:4326", CRS, lons, lats)
    x0, y0 = min(xs), min(ys)
    x1, y1 = max(xs), max(ys)
    w = int(np.ceil((x1 - x0) / RES))
    h = int(np.ceil((y1 - y0) / RES))
    return from_origin(x0, y1, RES, RES), w, h, (x0, y0, x1, y1)


def read_into_grid(href: str, dst_transform, w, h) -> tuple[np.ndarray, np.ndarray]:
    """Reproject one remote band into the target grid; returns (array, valid mask)."""
    dst = np.zeros((h, w), dtype="uint16")
    valid = np.zeros((h, w), dtype="uint8")
    with rasterio.open(href + "?" + token()) as ds:
        b = (dst_transform.c, dst_transform.f + dst_transform.e * h,
             dst_transform.c + dst_transform.a * w, dst_transform.f)
        win = from_bounds(*b, ds.transform).round_offsets().round_lengths()
        col0 = max(0, int(win.col_off))
        row0 = max(0, int(win.row_off))
        col1 = min(ds.width, int(win.col_off + win.width))
        row1 = min(ds.height, int(win.row_off + win.height))
        if col1 - col0 <= 0 or row1 - row0 <= 0:
            log(f"    no overlap with {os.path.basename(href)[:60]}")
            return dst, valid
        win = rasterio.windows.Window(col0, row0, col1 - col0, row1 - row0)
        src = ds.read(1, window=win, boundless=True, fill_value=0)
        tmp = np.zeros((h, w), dtype="uint16")
        reproject(source=src, destination=tmp,
                  src_transform=ds.window_transform(win), src_crs=ds.crs, src_nodata=0,
                  dst_transform=dst_transform, dst_crs=CRS, dst_nodata=0,
                  resampling=Resampling.nearest if ds.res[0] > RES * 1.5 else Resampling.bilinear)
    valid = (tmp > 0).astype("uint8")
    return tmp, valid


def main() -> int:
    dates = sys.argv[1:] or ["2026-05-31"]
    with open(os.path.join(STAC, "s2all.json"), encoding="utf-8") as fh:
        feats = json.load(fh)["features"]
    tgt, w, h, bounds = target_grid()
    log(f"target grid {w}x{h} res {RES} m, bounds {[round(v) for v in bounds]}")
    manifest = {}
    for date in dates:
        items = [f for f in feats if f["properties"]["datetime"][:10] == date]
        if not items:
            log(f"{date}: no items")
            continue
        log(f"{date}: {len(items)} granule(s) -> " + ", ".join(
            f"{f['properties'].get('s2:mgrs_tile')}({f['properties']['eo:cloud_cover']:.0f}%)"
            for f in items))
        cubes = {}
        cover = {}
        for band in BANDS:
            acc = np.zeros((h, w), dtype="uint16")
            seen = np.zeros((h, w), dtype="uint8")
            for f in items:
                asset = f["assets"].get(band)
                if asset is None:
                    continue
                arr, valid = None, None
                for attempt in range(4):
                    try:
                        arr, valid = read_into_grid(asset["href"], tgt, w, h)
                        break
                    except Exception as exc:  # noqa: BLE001
                        log(f"    read retry {attempt + 1}: {type(exc).__name__}: {str(exc)[:120]}")
                        time.sleep(4 * (attempt + 1))
                if arr is None:
                    raise RuntimeError(f"cannot read {asset['href'][:80]}")
                take = (seen == 0) & (valid == 1)
                acc[take] = arr[take]
                seen[take] = 1
            cubes[band] = acc
            cover[band] = float(seen.mean())
            log(f"  {band}: coverage {cover[band]:.3f}")
        cubes["VALID"] = np.stack([(cubes[b] > 0).astype("uint16") for b in BANDS]).min(0)
        dst = os.path.join(OUT, f"S2L2A_{date.replace('-', '')}_{CRS.replace(':', '')}_10m.tif")
        os.makedirs(OUT, exist_ok=True)
        prof = dict(driver="GTiff", width=w, height=h, count=6, dtype="uint16",
                    crs=CRS, transform=tgt, nodata=0, compress="deflate", predictor=2,
                    tiled=True, blockxsize=256, blockysize=256)
        tmp = dst + ".part"
        with rasterio.open(tmp, "w", **prof) as out:
            for i, band in enumerate(BANDS + ["VALID"], start=1):
                out.write(cubes[band], i)
                out.set_band_description(i, band)
        os.replace(tmp, dst)
        manifest[date] = dict(path=os.path.relpath(dst, ROOT), bands=BANDS + ["VALID"],
                              coverage=cover, granules=[f["id"] for f in items],
                              valid_frac=float(cubes["VALID"].mean()))
        log(f"  wrote {os.path.basename(dst)} ({os.path.getsize(dst) / 1e6:.0f} MB), "
            f"valid {manifest[date]['valid_frac']:.3f}")
        with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(aoi=AOI, crs=CRS, res_m=RES, grid=dict(width=w, height=h,
                              transform=list(tgt)[:6]), dates=manifest), fh, indent=2,
                      ensure_ascii=False)
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

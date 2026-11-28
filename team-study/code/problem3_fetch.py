"""Fetch public RTC and optical bands onto one reservoir-inclusive screening grid."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "q3_cache"
API = "https://planetarycomputer.microsoft.com/api"
CRS = "EPSG:32649"
RESOLUTION = 80
WEST, NORTH = 294180, 2545850
WIDTH, HEIGHT = 714, 782
TRANSFORM = from_origin(WEST, NORTH, RESOLUTION, RESOLUTION)
SAR_IDS = {
    "2026-06-27": "S1A_IW_GRDH_1SDV_20260627T105002_20260627T105027_065154_08368F_rtc",
    "2026-07-04": "S1D_IW_GRDH_1SDV_20260704T104923_20260704T104948_003523_0063E9_rtc",
    "2026-07-16": "S1D_IW_GRDH_1SDV_20260716T104923_20260716T104948_003698_0069DD_rtc",
}
OPTICAL_PASSES = {
    "2026-04-09": "20260409T031539",
    "2026-05-31": "20260531T030521",
    "2026-07-10": "20260710T030521",
}
SESSION = requests.Session()


def get_json(url, params=None):
    response = SESSION.get(url, params=params, timeout=35)
    response.raise_for_status()
    return response.json()


@lru_cache(maxsize=2)
def collection_token(collection):
    return get_json(f"{API}/sas/v1/token/{collection}")["token"]


def read_band(url, collection, resampling, dtype):
    # Signed URLs are ephemeral. Only the unsigned assets enter provenance.
    signed = f"{url}?{collection_token(collection)}"
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="35",
                      GDAL_HTTP_MAX_RETRY="2", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff"):
        with rasterio.open(signed) as base:
            overviews = base.overviews(1)
            matches = [index for index, factor in enumerate(overviews) if factor * abs(base.res[0]) <= RESOLUTION]
            if not matches:
                raise ValueError("The remote asset lacks a usable overview")
        with rasterio.open(signed, overview_level=matches[-1]) as source:
            with WarpedVRT(source, crs=CRS, transform=TRANSFORM, width=WIDTH, height=HEIGHT,
                           nodata=0, resampling=resampling) as vrt:
                return vrt.read(1, out_dtype=dtype)


def save_atomic(path, **arrays):
    part = path.with_suffix(".part")
    with part.open("wb") as buffer:
        np.savez_compressed(buffer, **arrays)
    os.replace(part, path)


def sar(date, product_id):
    collection = "sentinel-1-rtc"
    item_url = f"{API}/stac/v1/collections/{collection}/items/{product_id}"
    item = get_json(item_url)
    props = item["properties"]
    url = item["assets"]["vv"]["href"]
    path = CACHE / f"vv_{date}.npz"
    if not path.is_file():
        print(f"{date}: reading VV overview", flush=True)
        values = read_band(url, collection, Resampling.average, "float32")
        if np.count_nonzero(values > 0) <= values.size / 2:
            raise ValueError(f"Insufficient VV coverage for {product_id}")
        save_atomic(path, power=values)
    print(f"{date}: {product_id}", flush=True)
    return {"id": product_id, "item": item_url, "asset": url,
            "utc": props["datetime"], "relative_orbit": props["sat:relative_orbit"],
            "processed": props.get("created")}


def optical(date, timestamp):
    collection = "sentinel-2-l2a"
    bbox = "108.99,22.443,109.556,23.025"
    search = {"collections": collection, "bbox": bbox,
              "datetime": f"{date}T00:00:00Z/{date}T23:59:59Z", "limit": 100}
    features = get_json(f"{API}/stac/v1/search", search)["features"]
    products = sorted((item for item in features if timestamp in item["id"]),
                      key=lambda item: ("_T49" not in item["id"], item["id"]))
    if not products:
        raise ValueError(f"No Sentinel-2 products for {timestamp}")
    path = CACHE / f"optical_{date}.npz"
    reading = not path.is_file()
    classification = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    coverage = np.zeros((HEIGHT, WIDTH), dtype=bool)
    metadata = []
    for item in products:
        assets = {key: item["assets"][key]["href"] for key in ("SCL", "B03", "B08")}
        record = {"id": item["id"], "utc": item["properties"]["datetime"], "assets": assets}
        if reading:
            print(f"{item['id']}: reading SCL overview", flush=True)
            scl = read_band(assets["SCL"], collection, Resampling.nearest, "uint8")
            available = np.isin(scl, [4, 5, 6]) & ~coverage
            if np.any(available):
                green = read_band(assets["B03"], collection, Resampling.average, "uint16")
                nir = read_band(assets["B08"], collection, Resampling.average, "uint16")
                # These L2A products use a shared additive offset of -1000 DN.
                # With positive surface reflectance sum, NDWI > 0 iff G > NIR.
                available &= (green > 0) & (nir > 0)
                classification[available] = ((scl[available] == 6)
                                             | ((green[available].astype(np.uint32) + nir[available] > 2000)
                                                & (green[available] > nir[available])))
                coverage |= available
            print(f"{item['id']}: clear {np.count_nonzero(coverage):,} cells", flush=True)
        metadata.append(record)
    if reading:
        save_atomic(path, water=classification, coverage=coverage)
    return {"catalogue_query": f"{API}/stac/v1/search?{urlencode(search)}", "products": metadata}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = {"utc_retrieved": datetime.now(timezone.utc).isoformat(), "crs": CRS,
                "transform": list(TRANSFORM)[:6], "shape": [HEIGHT, WIDTH],
                "sar": {}, "optical": {}}
    for date, product_id in SAR_IDS.items():
        manifest["sar"][date] = sar(date, product_id)
    for date, timestamp in OPTICAL_PASSES.items():
        manifest["optical"][date] = optical(date, timestamp)
    (CACHE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, rasterio.errors.RasterioError) as exc:
        raise SystemExit(f"Public catalogue/COG access failed ({type(exc).__name__}).") from None

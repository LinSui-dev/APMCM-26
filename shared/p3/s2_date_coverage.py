"""Union-coverage check for candidate Sentinel-2 scenes over the Hengzhou AOI.

STAC-only (no raster reads), so it is cheap: for every candidate date it fetches the
scene footprints that intersect the AOI and reports how much of the AOI the union of
their bounding boxes covers.  Used to decide which pre-flood date(s) to download.
"""
from __future__ import annotations

import json
import sys
import urllib.request

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
AOI = (109.00, 22.45, 109.55, 22.90)  # lon_min, lat_min, lon_max, lat_max

DATES = ["2026-04-09", "2026-05-31", "2026-06-15", "2026-06-25", "2026-07-02"]


def search(dt_lo: str, dt_hi: str, limit: int = 60) -> list[dict]:
    body = {
        "collections": ["sentinel-2-l2a"],
        "bbox": list(AOI),
        "datetime": f"{dt_lo}T00:00:00Z/{dt_hi}T23:59:59Z",
        "limit": limit,
        "query": {"eo:cloud_cover": {"lt": 40}},
    }
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as fh:
        return json.load(fh).get("features", [])


def rect_cover(rects: list[tuple]) -> float:
    """Fraction of AOI covered by the union of axis-aligned lon/lat rectangles."""
    x0, y0, x1, y1 = AOI
    xs = {x0, x1}
    ys = {y0, y1}
    for a, b, c, d in rects:
        for v in (a, c):
            if x0 < v < x1:
                xs.add(v)
        for v in (b, d):
            if y0 < v < y1:
                ys.add(v)
    xs = sorted(xs)
    ys = sorted(ys)
    area = 0.0
    total = (x1 - x0) * (y1 - y0)
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            cx = 0.5 * (xs[i] + xs[i + 1])
            cy = 0.5 * (ys[j] + ys[j + 1])
            for a, b, c, d in rects:
                if a <= cx <= c and b <= cy <= d:
                    area += (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j])
                    break
    return area / total


def clip(bbox):
    a, b, c, d = bbox
    x0, y0, x1, y1 = AOI
    if c <= x0 or a >= x1 or d <= y0 or b >= y1:
        return None
    return (max(a, x0), max(b, y0), min(c, x1), min(d, y1))


def main() -> None:
    out = {}
    for d in DATES:
        feats = search(d, d)
        rects = [r for r in (clip(f["bbox"]) for f in feats) if r]
        cov = rect_cover(rects) if rects else 0.0
        tiles = sorted({f["id"].split("_")[5] for f in feats if len(f["id"].split("_")) > 5})
        clouds = sorted(round(f["properties"]["eo:cloud_cover"], 2) for f in feats)
        out[d] = {"n": len(feats), "coverage": round(cov, 3), "tiles": tiles,
                  "clouds": clouds}
        print(f"{d}  n={len(feats):3d}  coverage={cov:5.3f}  tiles={','.join(tiles)}")
        print(f"          clouds={clouds}")
    # best two-date combination
    from itertools import combinations
    best = None
    for a, b in combinations(out, 2):
        # union coverage is not additive; recompute from stored per-date rects
        pass
    with open("stac/s2_date_coverage.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    sys.exit(main())

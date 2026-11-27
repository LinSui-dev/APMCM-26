"""Sampling of the ESA WorldCover 10 m land-cover PROXY onto patch grids.

WorldCover is used ONLY as a land-cover proxy for the FP/FN stratification.
It is NOT ground truth, it never enters any training, and it never changes the
locked official P1 metrics. The 2021 vintage and 10 m resolution vs this 2024
flood event are documented limitations (see 方案.md section on limitations).

Two read backends:
  * rasterio (preferred; installed on the work computer): any CRS, vectorized
    nearest-neighbour sampling, windowed reads (no need to hold whole tiles);
  * pure Pillow + unet_fusion.georef (fallback): decodes the tile and parses
    its geotags; restricted to geographic (EPSG:4326) tiles and loads the whole
    tile - prefer a regional crop when using this backend.

Sampling: the patch's own georeferencing gives the lon/lat of every pixel
center on the patch grid (row/col aligned with label and prediction - no
resampling, no reprojection of the label onto the SAR grid). Each center is
mapped to the nearest WorldCover pixel. A patch may span several tiles; tiles
are merged with first-valid-wins in the configured order (a regional crop
covering the whole study area avoids this entirely).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("landcover_fpfn")

# Deterministic nearest-neighbour rounding: floor(x + 0.5 + _TIE_EPS).
# _TIE_EPS (1e-7 of a tile pixel) absorbs float noise from the coordinate
# subtraction (~1e-11 pixel) so exact .5 ties always resolve to the + side,
# identically in both backends and independent of the window offset.
_TIE_EPS = 1e-7


def _iter_tif_paths(entries) -> list[Path]:
    out: list[Path] = []
    for e in entries or []:
        p = Path(str(e))
        if p.is_dir():
            found = sorted(p.rglob("*.tif")) + sorted(p.rglob("*.TIF"))
            if not found:
                log.warning("WorldCover directory has no *.tif files: %s", p)
            out.extend(found)
        elif p.exists():
            out.append(p)
        else:
            log.warning("WorldCover path not found: %s", p)
    return out


class _Tile:
    """One WorldCover GeoTIFF tile/crop, read lazily."""

    def __init__(self, path: Path, nodata: int):
        self.path = Path(path)
        self.nodata = int(nodata)
        self.ds = None          # open rasterio DatasetReader (kept for the run)
        self.arr = None         # full array, PIL backend only
        self.crs = None
        self.origin_x = self.origin_y = None
        self.dx = self.dy = None
        self.backend: str | None = None
        self._bbox = None       # (minlon, minlat, maxlon, maxlat) or None
        self._loaded = False

    # ------------------------------------------------------------------ load
    def _load_rasterio(self) -> None:
        import rasterio

        self.ds = rasterio.open(self.path)
        t = self.ds.transform
        self.crs = self.ds.crs
        self.origin_x, self.origin_y = float(t.c), float(t.f)
        self.dx, self.dy = float(t.a), float(t.e)
        if self.crs is not None and self.crs.is_geographic:
            w, h = self.ds.width, self.ds.height
            xs = sorted([self.origin_x, self.origin_x + w * self.dx])
            ys = sorted([self.origin_y, self.origin_y + h * self.dy])
            self._bbox = (xs[0], ys[0], xs[1], ys[1])
        else:
            self._bbox = None  # projected: no geographic bbox -> always sampled
        self.backend = "rasterio"

    def _load_pil(self) -> None:
        from PIL import Image
        from unet_fusion import georef

        with Image.open(self.path) as im:
            self.arr = np.asarray(im).astype(np.int32)
        g = georef.parse_georef_pil(self.path.read_bytes())
        if g is None or not g.ok:
            raise RuntimeError("no usable georeferencing (Pillow TIFF tags)")
        if g.kind != "geographic":
            raise RuntimeError(
                "the pure-Pillow backend needs a geographic (EPSG:4326) tile; "
                f"this tile has kind={g.kind} - install rasterio or re-project the crop"
            )
        self.origin_x, self.origin_y = g.origin_x, g.origin_y
        self.dx, self.dy = g.dx, g.dy
        self.crs = g.crs
        h, w = self.arr.shape
        xs = sorted([self.origin_x, self.origin_x + w * self.dx])
        ys = sorted([self.origin_y, self.origin_y + h * self.dy])
        self._bbox = (xs[0], ys[0], xs[1], ys[1])
        self.backend = "pil"

    def load(self) -> bool:
        if self._loaded:
            return True
        errs = []
        for fn in (self._load_rasterio, self._load_pil):
            try:
                fn()
                self._loaded = True
                log.info("WorldCover tile loaded (%s): %s", self.backend, self.path)
                return True
            except Exception as e:  # noqa: BLE001 - try next backend
                errs.append(f"{fn.__name__}: {e}")
                self._close()
        log.warning("cannot read WorldCover tile %s (%s)", self.path, "; ".join(errs))
        return False

    def _close(self) -> None:
        if self.ds is not None:
            try:
                self.ds.close()
            except Exception:  # noqa: BLE001
                pass
            self.ds = None
        self.arr = None
        self._loaded = False

    def close(self) -> None:
        self._close()

    # --------------------------------------------------------------- sample
    def _sample_rasterio(self, lon_g, lat_g, nodata):
        from rasterio.windows import from_bounds

        assert self.ds is not None
        if self.crs is not None and self.crs.is_geographic:
            x, y = lon_g, lat_g
        else:
            from rasterio.warp import transform as rio_transform

            x, y = rio_transform("EPSG:4326", self.crs, lon_g, lat_g)
        from rasterio.windows import Window

        pad = max(abs(self.dx), abs(self.dy)) * 3.0  # a few WorldCover pixels
        window = from_bounds(
            float(x.min()) - pad, float(y.min()) - pad,
            float(x.max()) + pad, float(y.max()) + pad,
            self.ds.transform,
        )
        # Round the window offsets to INTEGERS so that read() and
        # window_transform() describe the same pixel grid (from_bounds returns
        # offsets with float noise).
        window = Window(int(round(window.col_off)), int(round(window.row_off)),
                        int(round(window.width)), int(round(window.height)))
        arr = self.ds.read(1, window=window)
        t = self.ds.window_transform(window)
        col_f = (x - float(t.c)) / float(t.a) - 0.5
        row_f = (y - float(t.f)) / float(t.e) - 0.5
        cc = np.floor(col_f + 0.5 + _TIE_EPS).astype(np.int64)
        rr = np.floor(row_f + 0.5 + _TIE_EPS).astype(np.int64)
        valid = (cc >= 0) & (cc < arr.shape[1]) & (rr >= 0) & (rr < arr.shape[0])
        out = np.full(lon_g.shape, nodata, np.int32)
        out[valid] = arr[rr[valid], cc[valid]].astype(np.int32)
        valid &= out != nodata
        return out, valid

    def _sample_pil(self, lon_g, lat_g, nodata):
        assert self.arr is not None
        col_f = (lon_g - self.origin_x) / self.dx - 0.5
        row_f = (lat_g - self.origin_y) / self.dy - 0.5
        cc = np.floor(col_f + 0.5 + _TIE_EPS).astype(np.int64)
        rr = np.floor(row_f + 0.5 + _TIE_EPS).astype(np.int64)
        valid = (cc >= 0) & (cc < self.arr.shape[1]) & (rr >= 0) & (rr < self.arr.shape[0])
        out = np.full(lon_g.shape, nodata, np.int32)
        out[valid] = self.arr[rr[valid], cc[valid]]
        valid &= out != nodata
        return out, valid

    def sample_patch(self, g_sar, h: int = 256, w: int = 256):
        """Nearest-neighbour WorldCover codes on the patch's own grid.
        Returns (codes (h,w) int32 with nodata where uncovered, valid (h,w) bool)."""
        cols = np.arange(w, dtype=np.float64)
        rows = np.arange(h, dtype=np.float64)
        lons = g_sar.origin_x + (cols + 0.5) * g_sar.dx
        lats = g_sar.origin_y + (rows + 0.5) * g_sar.dy
        lon_g, lat_g = np.meshgrid(lons, lats)
        if self.backend == "rasterio" and self.ds is not None:
            return self._sample_rasterio(lon_g, lat_g, self.nodata)
        return self._sample_pil(lon_g, lat_g, self.nodata)

    def intersects(self, g_sar, h: int = 256, w: int = 256) -> bool:
        """Cheap geographic bbox test; True when the bbox is unknown."""
        if self._bbox is None:
            return True
        minlon, minlat, maxlon, maxlat = self._bbox
        xs = sorted([g_sar.origin_x, g_sar.origin_x + w * g_sar.dx])
        ys = sorted([g_sar.origin_y, g_sar.origin_y + h * g_sar.dy])
        return not (xs[1] < minlon or xs[0] > maxlon or ys[1] < minlat or ys[0] > maxlat)


class WorldCoverSet:
    """A set of WorldCover tiles; samples a patch by merging candidate tiles
    (first-valid-wins in configured order)."""

    def __init__(self, paths_cfg: dict, log):
        self.nodata = int(paths_cfg.get("nodata", 0))
        paths = _iter_tif_paths(paths_cfg.get("paths"))
        self.tiles: list[_Tile] = []
        for p in paths:
            t = _Tile(p, self.nodata)
            if t.load():
                self.tiles.append(t)
        if not self.tiles:
            raise RuntimeError(
                "no readable WorldCover tile/crop under worldcover.paths "
                f"(tried: {paths})"
            )

    def close(self) -> None:
        for t in self.tiles:
            t.close()

    def sample_patch(self, g_sar, h: int = 256, w: int = 256) -> np.ndarray:
        merged = np.full((h, w), self.nodata, np.int32)
        covered = np.zeros((h, w), bool)
        for t in self.tiles:
            if not t.intersects(g_sar, h, w):
                continue
            arr, valid = t.sample_patch(g_sar, h, w)
            take = valid & ~covered
            merged[take] = arr[take]
            covered |= take
        return merged

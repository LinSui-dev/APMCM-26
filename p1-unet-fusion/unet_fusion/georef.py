"""GeoTIFF georeferencing + per-row pixel area in m^2.

COPIED VERBATIM from the SAR baseline (`p1-sar-baseline/sar_baseline/georef.py`)
so that the area conversion stays exactly consistent across both pipelines.
The baseline was the author; the only addition is this header and the latitude
note below.

Area conversion always uses each image's OWN georeferencing (affine /
tiepoints / pixel scale), never a hard-coded global constant. For WGS 84
geographic grids the metric size of a pixel varies with latitude:

    R_N(phi) = a / sqrt(1 - e^2 * sin^2(phi))                  (prime vertical)
    R_M(phi) = a * (1 - e^2) / (1 - e^2 * sin^2(phi))^(3/2)    (meridian)
    dx_m(phi) = |dx_deg| * pi/180 * R_N(phi) * cos(phi)
    dy_m(phi) = |dy_deg| * pi/180 * R_M(phi)
    A_pix(row) = dx_m * dy_m        (at the row's center latitude)

with WGS 84 a = 6378137.0 m, e^2 = 6.69437999014e-3.

For this dataset the patches sit around ~29 deg N with a pixel scale of about
8.333e-5 deg: that yields roughly 8.1 m (E-W) x 9.3 m (N-S) ~= 75 m^2 per
pixel (NOT the equator-scale ~86 m^2). The code below never hard-codes that
number - it is computed per file from the file's own georeferencing.

Two parsing backends:
  * rasterio (preferred when installed): affine transform + CRS.
  * pure Pillow: TIFF tags 33550 (ModelPixelScale), 33922 (ModelTiepoint),
    34264 (ModelTransformation), 34735 (GeoKeyDirectory), 34737 (GeoAscii).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, replace

import numpy as np

WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3

_TAG_MODELPIXELSCALE = 33550
_TAG_MODELTIEPOINT = 33922
_TAG_MODELTRANSFORMATION = 34264
_TAG_GEOKEYDIRECTORY = 34735
_TAG_GEOASCIIPARAMS = 34737


@dataclass
class GeoRef:
    """Georeferencing of one raster.

    kind: 'geographic' (dx/dy in degrees) | 'metric' (dx/dy in meters) | 'none'
    origin_x/origin_y: native coordinates of the OUTER corner of pixel (0,0),
        i.e. the same convention as the rasterio transform / ModelTiepoint.
    """

    kind: str
    crs: str
    dx: float
    dy: float
    origin_x: float
    origin_y: float
    source: str  # 'rasterio' | 'pil' | 'fallback'
    width: int = 0
    height: int = 0

    @property
    def ok(self) -> bool:
        return self.kind in ("geographic", "metric")

    def center_lon_lat(self) -> tuple[float, float]:
        return (
            self.origin_x + self.width / 2.0 * self.dx,
            self.origin_y + self.height / 2.0 * self.dy,
        )


def row_areas_m2(g: GeoRef) -> np.ndarray:
    """Area of ONE pixel in each row, in m^2 (shape (H,)).

    Geographic grids: evaluated per row at the row-center latitude.
    Metric grids: constant |dx*dy| (north-up assumption).
    """
    if not g.ok:
        raise ValueError(f"no usable georeferencing (kind={g.kind}, source={g.source})")
    h = max(1, g.height)
    if g.kind == "metric":
        return np.full(h, float(abs(g.dx * g.dy)))
    lat = g.origin_y + (np.arange(h) + 0.5) * g.dy  # row-center latitudes
    phi = np.radians(lat)
    s2 = np.sin(phi) ** 2
    rn = WGS84_A / np.sqrt(1.0 - WGS84_E2 * s2)
    rm = WGS84_A * (1.0 - WGS84_E2) / np.power(1.0 - WGS84_E2 * s2, 1.5)
    dx_m = abs(g.dx) * (np.pi / 180.0) * rn * np.cos(phi)
    dy_m = abs(g.dy) * (np.pi / 180.0) * rm
    return dx_m * dy_m


def one_pixel_area_m2(g: GeoRef) -> float:
    """Area of one pixel at the image-center latitude, in m^2."""
    return float(row_areas_m2(g)[g.height // 2])


def area_of_mask_m2(mask: np.ndarray, g: GeoRef) -> float:
    """Total metric area of the True pixels of a 2-D mask (its own georef)."""
    return float(mask.sum(axis=1) @ row_areas_m2(g))


# --------------------------------------------------------------------------
# rasterio backend
# --------------------------------------------------------------------------

def parse_georef_rasterio(data: bytes) -> GeoRef:
    import rasterio

    with rasterio.MemoryFile(data) as mf, mf.open() as ds:
        t = ds.transform
        crs = ds.crs
        kind = "none"
        if crs is not None and crs.is_geographic:
            kind = "geographic"
        elif crs is not None and crs.is_projected:
            units = str(getattr(crs, "linear_units", "")).lower()
            if "metre" in units or "meter" in units:
                kind = "metric"
        return GeoRef(
            kind=kind,
            crs=str(crs),
            dx=float(t.a),
            dy=float(t.e),
            origin_x=float(t.c),
            origin_y=float(t.f),
            source="rasterio",
            width=int(ds.width),
            height=int(ds.height),
        )


# --------------------------------------------------------------------------
# pure-Pillow backend (no rasterio needed)
# --------------------------------------------------------------------------

def _parse_geokeys(keys) -> dict[int, int]:
    ks = [int(x) for x in keys]
    if len(ks) < 4:
        return {}
    out: dict[int, int] = {}
    n = ks[3]
    idx = 4
    for _ in range(n):
        if idx + 4 > len(ks):
            break
        kid, _loc, _cnt, val = ks[idx : idx + 4]
        out[kid] = val
        idx += 4
    return out


def _kind_from_geokeys(keys, ascii_params) -> str:
    """GTModelTypeGeoKey 1024: 1=projected, 2=geographic.
    GeographicTypeGeoKey 2048: 4326=WGS84, 32767=user-defined (name in GeoAscii).
    ProjectedCSTypeGeoKey 3072; ProjLinearUnitsGeoKey 3076: 9001=meters.
    """
    if keys is None:
        return "none"
    try:
        gk = _parse_geokeys(keys)
    except Exception:
        return "none"
    ascii_s = ""
    if ascii_params is not None:
        try:
            ascii_s = ascii_params.decode("ascii", "replace") if isinstance(ascii_params, bytes) else str(ascii_params)
        except Exception:
            ascii_s = ""
    model = gk.get(1024)
    geo = gk.get(2048)
    proj = gk.get(3072)
    if model == 2 or (model is None and geo is not None and geo != 32767):
        if geo == 4326 or "WGS" in ascii_s or "wgs" in ascii_s.lower():
            return "geographic"
    if model == 1 or (proj is not None and proj != 32767):
        units = gk.get(3076)
        if units in (None, 9001, 32767):
            return "metric"
    return "none"


def _crs_from_geokeys(keys, ascii_params) -> str:
    try:
        gk = _parse_geokeys(keys)
    except Exception:
        return "unknown"
    geo = gk.get(2048)
    if geo == 4326:
        return "EPSG:4326 (WGS 84)"
    proj = gk.get(3072)
    if proj is not None and proj != 32767:
        return f"EPSG:{proj}"
    ascii_s = ""
    if ascii_params is not None:
        try:
            ascii_s = ascii_params.decode("ascii", "replace") if isinstance(ascii_params, bytes) else str(ascii_params)
        except Exception:
            pass
    if ascii_s:
        return ascii_s.replace("\x00", " ").strip() or "unknown"
    return "unknown"


def parse_georef_pil(data: bytes) -> GeoRef | None:
    """Parse georeferencing from TIFF tags using only Pillow. Returns None if
    the file has no usable geotags."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            tags = im.tag_v2
            w, h = im.size
            scale = tags.get(_TAG_MODELPIXELSCALE)
            tie = tags.get(_TAG_MODELTIEPOINT)
            mat = tags.get(_TAG_MODELTRANSFORMATION)
            keys = tags.get(_TAG_GEOKEYDIRECTORY)
            ascii_params = tags.get(_TAG_GEOASCIIPARAMS)
    except Exception:
        return None

    if mat is not None and len(mat) >= 16:
        # ModelTransformation entries are signed already.
        dx, dy = float(mat[0]), float(mat[5])
        ox, oy = float(mat[3]), float(mat[7])
    elif scale is not None and tie is not None and len(scale) >= 2 and len(tie) >= 6:
        # ModelPixelScale is always positive; for the standard north-up
        # orientation (tag 274 = 1) rows run SOUTH, so dy is negative.
        dx, dy = float(scale[0]), -float(scale[1])
        ox, oy = float(tie[3]), float(tie[4])
        try:
            orient = tags.get(274)
            if orient is not None and int(orient) != 1:
                dy = float(scale[1])  # non-standard orientation: trust the raw sign
        except Exception:
            pass
    else:
        return None

    kind = _kind_from_geokeys(keys, ascii_params)
    crs = _crs_from_geokeys(keys, ascii_params)
    return GeoRef(kind=kind, crs=crs, dx=dx, dy=dy, origin_x=ox, origin_y=oy,
                  source="pil", width=int(w), height=int(h))


def fallback_georef(cfg_georef: dict, width: int, height: int) -> GeoRef:
    """Last-resort georef built from documented assumptions (flagged as
    source='fallback'). Used only when a file has no geotags at all."""
    d = float(cfg_georef["fallback_pixel_deg"])
    lat0 = float(cfg_georef["fallback_lat_deg"])
    return GeoRef(
        kind="geographic",
        crs="assumed WGS 84 (no geotags in file)",
        dx=d,
        dy=-d,
        origin_x=0.0,
        origin_y=lat0,
        source="fallback",
        width=width,
        height=height,
    )


def with_size(g: GeoRef, width: int, height: int) -> GeoRef:
    """Return a copy of the georef with explicit raster size (needed when the
    parser could not determine size, e.g. some fallback paths)."""
    return replace(g, width=width, height=height)

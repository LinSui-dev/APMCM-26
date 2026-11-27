"""Dataset access for the P1 U-Net fusion pipelines.

Source/zip handling (DirSource, ZipSource, _CachedSource, decode helpers) is
PORTED from the SAR baseline (`p1-sar-baseline/sar_baseline/io_data.py`) and
extended with:
  * pre-disaster OPTICAL reading as 4-channel RGBA uint8 (the 4th channel is
    an UNKNOWN auxiliary band - used as-is, never renamed);
  * an optional in-RAM pixel cache so training epochs do not re-decode files;
  * multi-directory sources ("dir1;dir2" path lists, for local smoke runs).

Reads the INNER zips directly (the official root archives are never
extracted), or a plain directory of extracted files. An optional per-file
disk cache copies individual files out of the zip on first access.

Pixel decoding: Pillow first (fast, pure Python), rasterio as fallback.
Georeferencing: rasterio when available, else the pure-Pillow TIFF-tag path
(see georef.py).
"""
from __future__ import annotations

import io
import logging
import os
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import georef

log = logging.getLogger("unet_fusion")


def decode_grayscale(data: bytes, name: str) -> np.ndarray:
    """Decode TIFF bytes to a 2-D uint8 grayscale array (PIL, then rasterio)."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(im.convert("L"))
    except Exception as pil_err:
        try:
            import rasterio

            with rasterio.MemoryFile(data) as mf, mf.open() as ds:
                arr = ds.read(1)
            if arr.ndim == 3:
                arr = arr[0]
            if arr.dtype != np.uint8:
                vmin, vmax = float(arr.min()), float(arr.max())
                arr = ((arr - vmin) * (255.0 / max(vmax - vmin, 1.0))).astype(np.uint8)
            return arr
        except Exception as rio_err:
            raise RuntimeError(f"cannot decode {name}: PIL: {pil_err}; rasterio: {rio_err}") from pil_err


def decode_optical(data: bytes, name: str) -> np.ndarray:
    """Decode the pre-disaster optical TIFF to a (4, H, W) uint8 RGBA array.

    The 4th channel is an UNKNOWN auxiliary band (it varies spatially and is
    not a display alpha) - it is kept as-is, /255-normalized like the others,
    and never given a physical name. Grayscale/RGB files are padded to 4
    channels (missing alpha filled with 255) so every input has 4 channels.
    """
    try:
        with Image.open(io.BytesIO(data)) as im:
            arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        return np.ascontiguousarray(arr.transpose(2, 0, 1))
    except Exception as pil_err:
        try:
            import rasterio

            with rasterio.MemoryFile(data) as mf, mf.open() as ds:
                arr = ds.read()
            if arr.ndim == 2:
                arr = arr[None, ...]
            n = arr.shape[0]
            if n == 1:
                g = arr[0].astype(np.uint8)
                out = np.stack([g, g, g, np.full_like(g, 255)], axis=0)
            elif n == 3:
                out = np.concatenate([arr.astype(np.uint8), np.full((1,) + arr.shape[1:], 255, np.uint8)], axis=0)
            else:
                out = arr[:4].astype(np.uint8)
            return np.ascontiguousarray(out)
        except Exception as rio_err:
            raise RuntimeError(f"cannot decode {name}: PIL: {pil_err}; rasterio: {rio_err}") from pil_err


class _BaseSource:
    """A source of per-file bytes keyed by file basename."""

    def open_bytes(self, name: str) -> bytes | None:  # pragma: no cover
        raise NotImplementedError

    def available_ids(self, template_re: re.Pattern) -> set[int]:  # pragma: no cover
        raise NotImplementedError


class DirSource(_BaseSource):
    """A plain directory (recursive) of already-extracted files.

    The path may be a LIST of directories separated by ';' (used by local
    smoke runs to read from two sample folders at once).
    """

    def __init__(self, root: str | Path):
        self.roots = [Path(p) for p in str(root).split(";") if p.strip()]
        self._index: dict[str, Path] | None = None

    def _build_index(self) -> dict[str, Path]:
        if self._index is None:
            self._index = {}
            for root in self.roots:
                for dirpath, _dirnames, filenames in os.walk(root, followlinks=True):
                    for fn in filenames:
                        self._index.setdefault(fn.lower(), Path(dirpath) / fn)
        return self._index

    def open_bytes(self, name: str) -> bytes | None:
        p = self._build_index().get(name.lower())
        return p.read_bytes() if p is not None else None

    def available_ids(self, template_re: re.Pattern) -> set[int]:
        ids: set[int] = set()
        for fn in self._build_index():
            m = template_re.fullmatch(fn)
            if m:
                ids.add(int(m.group(1)))
        return ids

    def __repr__(self) -> str:
        return f"DirSource({self.roots})"


class ZipSource(_BaseSource):
    """A zip archive read in place: files are streamed out by entry name,
    nothing is extracted."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._zf = zipfile.ZipFile(self.path)
        self._index: dict[str, str] | None = None

    def _build_index(self) -> dict[str, str]:
        if self._index is None:
            self._index = {}
            for n in self._zf.namelist():
                if n.endswith("/"):
                    continue
                self._index.setdefault(os.path.basename(n).lower(), n)
        return self._index

    def open_bytes(self, name: str) -> bytes | None:
        entry = self._build_index().get(name.lower())
        return self._zf.read(entry) if entry is not None else None

    def available_ids(self, template_re: re.Pattern) -> set[int]:
        ids: set[int] = set()
        for fn in self._build_index():
            m = template_re.fullmatch(fn)
            if m:
                ids.add(int(m.group(1)))
        return ids

    def __repr__(self) -> str:
        return f"ZipSource({self.path})"


class _CachedSource(_BaseSource):
    """Wraps a source with a per-file disk cache (copy-out, not extraction).

    The cache directory is created LAZILY (only when the first file is
    written), and caching is disabled outright when a Windows absolute path
    (e.g. "D:/...") is used as cache_dir on a non-Windows OS - this keeps an
    accidental run with the work-computer defaults from creating a literal
    "D:" directory next to the project.
    """

    _WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")

    def __init__(self, inner: _BaseSource, cache_dir: str | Path):
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.disabled = False
        if os.name != "nt" and self._WINDOWS_ABS_RE.match(str(cache_dir)):
            self.disabled = True
            log.warning(
                "cache_dir '%s' is a Windows absolute path but this is not Windows; "
                "file caching is DISABLED for this run (nothing will be written there)",
                cache_dir,
            )

    def open_bytes(self, name: str) -> bytes | None:
        if self.disabled:
            return self.inner.open_bytes(name)
        cp = self.cache_dir / name
        if cp.exists():
            return cp.read_bytes()
        b = self.inner.open_bytes(name)
        if b is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(cp.suffix + ".tmp")
            tmp.write_bytes(b)
            os.replace(tmp, cp)
        return b

    def available_ids(self, template_re: re.Pattern) -> set[int]:
        return self.inner.available_ids(template_re)

    def __repr__(self) -> str:
        return f"CachedSource({self.inner}, cache={self.cache_dir}, disabled={self.disabled})"


def make_source(path: str, cache_dir: str | None) -> _BaseSource:
    p = Path(str(path).split(";")[0])
    src: _BaseSource
    if p.suffix.lower() == ".zip":
        if not p.exists():
            raise FileNotFoundError(f"zip source not found: {p}")
        src = ZipSource(p)
    else:
        dirs = [Path(x) for x in str(path).split(";") if x.strip()]
        for d in dirs:
            if not d.is_dir():
                raise FileNotFoundError(f"directory source not found: {d}")
        src = DirSource(str(path))
    if cache_dir:
        src = _CachedSource(src, cache_dir)
    return src


class FusionDataset:
    """Per-id access to optical, SAR, label and georeferencing, memoized.

    RAM cache (data.ram_cache): decoded pixel arrays are kept in memory after
    the first read so training epochs do not touch the disk/zip again.
    """

    def __init__(self, cfg: dict):
        d = cfg["data"]
        self.cfg = cfg
        self.optical_src = make_source(d["optical_source"], d.get("cache_dir"))
        self.sar_src = make_source(d["sar_source"], d.get("cache_dir"))
        self.label_src = make_source(d["label_source"], d.get("cache_dir"))
        self.optical_re = self._template_re(d["optical_template"])
        self.sar_re = self._template_re(d["sar_template"])
        self.label_re = self._template_re(d["label_template"])
        self.ram_cache = bool(d.get("ram_cache", True))
        self._ram: dict[tuple, np.ndarray] = {}
        self._warned: set[str] = set()
        self._georef_cache: dict = {}
        self._areas_cache: dict = {}

    @staticmethod
    def _template_re(tpl: str) -> re.Pattern:
        esc = re.escape(tpl).replace(re.escape("{id}"), r"(\d+)")
        return re.compile(esc + r"\.tif", re.IGNORECASE)

    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            log.warning("%s", msg)

    def discover_ids(self) -> list[int]:
        d = self.cfg["data"]
        if d.get("sample_ids"):
            wanted = [int(x) for x in d["sample_ids"]]
        else:
            rng = range(int(d["id_min"]), int(d["id_max"]) + 1)
            available = self.sar_src.available_ids(self.sar_re)
            if available:
                wanted = [i for i in rng if i in available]
            else:
                wanted = list(rng)
        if d.get("max_samples") is not None:
            wanted = wanted[: int(d["max_samples"])]
        return wanted

    def optical_name(self, i: int) -> str:
        return f"{self.cfg['data']['optical_template'].format(id=i)}.tif"

    def sar_name(self, i: int) -> str:
        return f"{self.cfg['data']['sar_template'].format(id=i)}.tif"

    def label_name(self, i: int) -> str:
        return f"{self.cfg['data']['label_template'].format(id=i)}.tif"

    # -- pixel data ------------------------------------------------------

    def _read(self, src: _BaseSource, name: str, i: int, kind: str) -> np.ndarray | None:
        key = (kind, i)
        if self.ram_cache and key in self._ram:
            return self._ram[key]
        b = src.open_bytes(name)
        if b is None:
            self._warn_once(f"missing:{name}", f"file not found in source {src}: {name} (id {i})")
            return None
        if kind == "optical":
            arr = decode_optical(b, name)
        elif kind == "sar":
            arr = decode_grayscale(b, name)
        else:  # label
            arr = decode_grayscale(b, name)
            vals = np.unique(arr)
            if not set(vals.tolist()) <= {0, 1}:
                self._warn_once(
                    f"label-values:{i}",
                    f"label {i} has values {vals.tolist()}; binarized with >0 as flooded",
                )
            arr = (arr > 0).astype(np.uint8)
        if self.ram_cache:
            self._ram[key] = arr
        return arr

    def read_optical(self, i: int) -> np.ndarray | None:
        """(4, H, W) uint8 RGBA. The 4th channel is an unknown auxiliary band."""
        return self._read(self.optical_src, self.optical_name(i), i, "optical")

    def read_sar(self, i: int) -> np.ndarray | None:
        """(H, W) uint8 grayscale."""
        return self._read(self.sar_src, self.sar_name(i), i, "sar")

    def read_label(self, i: int) -> np.ndarray | None:
        """Label binarized to {0,1}: label convention is 1 = newly flooded."""
        return self._read(self.label_src, self.label_name(i), i, "label")

    def drop_ram_cache(self) -> None:
        """Free the decoded-pixel cache (call once after training)."""
        self._ram = {}

    # -- georeferencing ---------------------------------------------------

    def read_georef(self, i: int, which: str = "sar") -> georef.GeoRef | None:
        """which: 'sar' | 'label'. Falls back per config when tags are missing."""
        key = (i, which)
        if key in self._georef_cache:
            return self._georef_cache[key]
        src = self.sar_src if which == "sar" else self.label_src
        name = self.sar_name(i) if which == "sar" else self.label_name(i)
        b = src.open_bytes(name)
        g: georef.GeoRef | None = None
        backend = self.cfg["data"]["backend"]
        if b is not None:
            if backend != "pil":
                try:
                    g = georef.parse_georef_rasterio(b)
                except Exception as e:
                    if backend == "rasterio":
                        self._warn_once(f"rio-georef:{name}", f"rasterio georef failed for {name}: {e}")
                    g = None
            if g is None or not g.ok:
                try:
                    g = georef.parse_georef_pil(b)
                except Exception as e:
                    self._warn_once(f"pil-georef:{name}", f"Pillow georef failed for {name}: {e}")
                    g = None
        if g is not None and g.ok:
            if g.width == 0 or g.height == 0:
                img = self._read(src, name, i, "sar" if which == "sar" else "label")
                if img is not None:
                    g = georef.with_size(g, img.shape[1], img.shape[0])
        if g is None or not g.ok:
            if which == "label" and self.cfg["georef"]["label_georef_fallback"] == "use_sar":
                g_sar = self.read_georef(i, "sar")
                if g_sar is not None:
                    g = georef.replace(g_sar, source=g_sar.source + "+label-fallback")
            else:
                img = self._read(src, name, i, "sar" if which == "sar" else "label")
                if img is None:
                    self._georef_cache[key] = None
                    return None
                g = georef.fallback_georef(self.cfg["georef"], img.shape[1], img.shape[0])
                self._warn_once(
                    f"georef-fallback:{name}",
                    f"no usable geotags in {name} (id {i}); using documented fallback constants "
                    f"(pixel={self.cfg['georef']['fallback_pixel_deg']} deg, lat={self.cfg['georef']['fallback_lat_deg']})",
                )
        self._georef_cache[key] = g
        return g

    def row_areas(self, i: int, which: str = "sar") -> np.ndarray | None:
        """Per-row one-pixel areas (m^2) for the given image, memoized."""
        key = (i, which)
        if key in self._areas_cache:
            return self._areas_cache[key]
        g = self.read_georef(i, which)
        if g is None or not g.ok:
            self._areas_cache[key] = None
            return None
        arr = georef.row_areas_m2(g)
        self._areas_cache[key] = arr
        return arr

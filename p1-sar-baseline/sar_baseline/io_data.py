"""Dataset access for the P1 SAR baseline.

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

log = logging.getLogger("sar_baseline")


def decode_image(data: bytes, name: str) -> np.ndarray:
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


class _BaseSource:
    """A source of per-file bytes keyed by file basename."""

    def open_bytes(self, name: str) -> bytes | None:  # pragma: no cover
        raise NotImplementedError

    def available_ids(self, template_re: re.Pattern) -> set[int]:  # pragma: no cover
        raise NotImplementedError


class DirSource(_BaseSource):
    """A plain directory (recursive) of already-extracted files."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._index: dict[str, Path] | None = None

    def _build_index(self) -> dict[str, Path]:
        if self._index is None:
            self._index = {}
            for dirpath, _dirnames, filenames in os.walk(self.root, followlinks=True):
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
        return f"DirSource({self.root})"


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
    """Wraps a source with a per-file disk cache (copy-out, not extraction)."""

    def __init__(self, inner: _BaseSource, cache_dir: str | Path):
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def open_bytes(self, name: str) -> bytes | None:
        cp = self.cache_dir / name
        if cp.exists():
            return cp.read_bytes()
        b = self.inner.open_bytes(name)
        if b is not None:
            tmp = cp.with_suffix(cp.suffix + ".tmp")
            tmp.write_bytes(b)
            os.replace(tmp, cp)
        return b

    def available_ids(self, template_re: re.Pattern) -> set[int]:
        return self.inner.available_ids(template_re)

    def __repr__(self) -> str:
        return f"CachedSource({self.inner}, cache={self.cache_dir})"


def make_source(path: str, cache_dir: str | None) -> _BaseSource:
    p = Path(path)
    src: _BaseSource
    if p.suffix.lower() == ".zip":
        if not p.exists():
            raise FileNotFoundError(f"zip source not found: {p}")
        src = ZipSource(p)
    else:
        if not p.is_dir():
            raise FileNotFoundError(f"directory source not found: {p}")
        src = DirSource(p)
    if cache_dir:
        src = _CachedSource(src, cache_dir)
    return src


class Dataset:
    """Per-id access to SAR, label and georeferencing, with memoization."""

    def __init__(self, cfg: dict):
        d = cfg["data"]
        self.cfg = cfg
        self.sar_src = make_source(d["sar_source"], d.get("cache_dir"))
        self.label_src = make_source(d["label_source"], d.get("cache_dir"))
        self.sar_re = self._template_re(d["sar_template"])
        self.label_re = self._template_re(d["label_template"])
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

    def sar_name(self, i: int) -> str:
        return f"{self.cfg['data']['sar_template'].format(id=i)}.tif"

    def label_name(self, i: int) -> str:
        return f"{self.cfg['data']['label_template'].format(id=i)}.tif"

    # -- pixel data ------------------------------------------------------

    def _read(self, src: _BaseSource, name: str, i: int) -> np.ndarray | None:
        b = src.open_bytes(name)
        if b is None:
            self._warn_once(f"missing:{name}", f"file not found in source {src}: {name} (id {i})")
            return None
        return decode_image(b, name)

    def read_sar(self, i: int) -> np.ndarray | None:
        return self._read(self.sar_src, self.sar_name(i), i)

    def read_label(self, i: int) -> np.ndarray | None:
        """Label binarized to {0,1}: label convention is 1 = newly flooded."""
        lab = self._read(self.label_src, self.label_name(i), i)
        if lab is None:
            return None
        vals = np.unique(lab)
        if not set(np.unique(vals).tolist()) <= {0, 1}:
            self._warn_once(
                f"label-values:{i}",
                f"label {i} has values {vals.tolist()}; binarized with >0 as flooded",
            )
        return (lab > 0).astype(np.uint8)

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
                img = self._read(src, name, i)
                if img is not None:
                    g = georef.with_size(g, img.shape[1], img.shape[0])
        if g is None or not g.ok:
            if which == "label" and self.cfg["georef"]["label_georef_fallback"] == "use_sar":
                g_sar = self.read_georef(i, "sar")
                if g_sar is not None:
                    g = georef.replace(g_sar, source=g_sar.source + "+label-fallback")
            else:
                img = self._read(src, name, i)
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

    def accumulate_hist(self, ids: list[int]) -> np.ndarray:
        """Pooled 256-bin histogram of SAR gray values over the given ids."""
        hist = np.zeros(256, dtype=np.int64)
        n = 0
        for i in ids:
            img = self.read_sar(i)
            if img is None:
                continue
            hist += np.bincount(img.ravel(), minlength=256)
            n += 1
        if n == 0:
            raise RuntimeError("no SAR images could be read for the requested ids")
        return hist

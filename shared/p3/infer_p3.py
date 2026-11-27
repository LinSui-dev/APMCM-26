"""Problem 3 - transfer the Problem-1 concat U-Net to the Hengzhou 2026 event.

Pipeline (each stage cached on disk, all on the shared EPSG:32649 / 10 m grid):

  mosaic   pre-disaster optical mosaic: Sentinel-2 L2A of 2026-05-31 (primary)
           filled where invalid by 2026-04-09, bands B02,B03,B04,B08 + SCL
  water    pre-existing open water of that mosaic (SCL water class, refined with
           NDWI = (B03-B08)/(B03+B08) and Otsu on the non-water part)
  infer    tile the mosaic + a quantile-mapped Sentinel-1 VV scene through the
           Problem-1 concat U-Net (5 channels, weights of run 20261126_235633),
           overlap-averaged probabilities on the native grid
  stats    new inundation = flooded - pre-existing water, area/fraction/distribution
           tables and maps

Because the training patches were delivered as per-patch contrast-stretched 8-bit
images, the optical mosaic is stretched to 8-bit per inference tile (2nd/98th
percentile, like the training stack) before it enters the network.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import rasterio

P3 = Path(r"D:\Grok_working_space\apmcm-26\shared\p3")
UE = Path(r"D:\Grok_working_space\apmcm-26\p1-unet-fusion")
DERIVED = P3 / "derived"
CRS = "EPSG:32649"
PIX_M = 10.0
PIX_AREA_M2 = PIX_M * PIX_M

# The RGB order inside the released RGBA stack is undocumented.  "rgb" treats it as
# (R,G,B,NIR) i.e. B04,B03,B02,B08, which is how a true-colour RGBA PNG with the NIR
# band stored in the alpha slot would be written; "bgr" is the alternative.
READ_ORDER = {"rgb": [3, 2, 1, 4], "bgr": [1, 2, 3, 4]}

BANDS = ["B02", "B03", "B04", "B08"]
TILE = 256
STRIDE = 192


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- mosaic
def build_mosaic(primary: str, fill: str, sar_ref: str) -> Path:
    """Warp the pre-disaster S2 scenes onto the EXACT Sentinel-1 10 m grid.

    The two fetchers rounded their own grid origins independently (6 px apart), so the
    S2 mosaic has to be resampled onto the S1 grid or the inference tiles would mix
    mismatched pixels.
    """
    dst = DERIVED / "optical_pre_32649_10m.tif"
    if dst.exists():
        log(f"mosaic exists: {dst}")
        return dst
    DERIVED.mkdir(parents=True, exist_ok=True)
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    with rasterio.open(sar_ref) as s:
        W, H, tr = s.width, s.height, s.transform
    out = np.zeros((5, H, W), dtype="uint16")
    have = np.zeros((H, W), dtype="uint8")   # 0 missing, 1 primary, 2 fill, 3 inpainted
    CLOUD = np.array([1, 3, 8, 9, 10, 11])   # SCL classes unusable as optical reference
    for k, (path, code) in enumerate(((primary, 1), (fill, 2))):
        if not Path(path).exists():
            log(f"skip {path} (missing)")
            continue
        with rasterio.open(path) as src:
            with WarpedVRT(src, crs=CRS, transform=tr, width=W, height=H,
                           resampling=Resampling.nearest, nodata=0) as vrt:
                arr = vrt.read([1, 2, 3, 4, 5])
        # A cloudy pre-disaster reference is worse than no reference at all: the
        # network sees bright blobs where the water mask expects dark pixels.
        cloud = np.isin(arr[4], CLOUD)
        valid = (arr[0] > 0) & ~cloud
        take = (have == 0) & valid
        for b in range(5):
            out[b][take] = arr[b][take]
        have[take] = code
        log(f"{Path(path).name}: valid {valid.mean():.3f} "
            f"(cloud/shadow {(cloud & (arr[0] > 0)).mean():.3f}), took {take.mean():.3f} as code {code}")
    src_map = have.copy()
    still = have == 0
    if still.any():
        # nearest-neighbour inpainting for the few pixels cloudy on both dates
        from scipy import ndimage as ndi
        idx = ndi.distance_transform_edt(still, return_distances=False, return_indices=True)
        for b in range(5):
            out[b][still] = out[b][tuple(idx[:, still])]
        src_map[still] = 3
        log(f"inpainted {still.mean():.4f} of the grid from nearest valid pixel")
    log(f"grid {H}x{W}; covered {(have > 0).mean():.3f}; missing {still.mean():.3f}; "
        f"source mix " + ", ".join(f"{k}:{(have == k).mean():.3f}"
                                   for k in (1, 2, 3) if (have == k).any()))
    prof = dict(driver="GTiff", width=W, height=H, count=5, dtype="uint16", crs=CRS,
                transform=tr, nodata=0, compress="deflate", predictor=2,
                tiled=True, blockxsize=256, blockysize=256)
    tmp = str(dst) + ".part"
    with rasterio.open(tmp, "w", **prof) as o:
        for b, name in enumerate(BANDS + ["SCL"], start=1):
            o.write(out[b - 1], b)
            o.set_band_description(b, name)
    os.replace(tmp, dst)
    np.save(DERIVED / "mosaic_source.npy", src_map)
    log(f"wrote {dst}")
    return dst


def otsu(vals: np.ndarray) -> float:
    hist, edges = np.histogram(vals, bins=256, range=(float(vals.min()), float(vals.max())))
    hist = hist.astype("float64")
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma[~np.isfinite(sigma)] = -1
    k = int(np.argmax(sigma))
    return float(edges[k] + 0.5 * (edges[1] - edges[0]))


def build_prewater(mosaic: Path) -> Path:
    dst = DERIVED / "preflood_water.tif"
    if dst.exists():
        log(f"pre-water exists: {dst}")
        return dst
    with rasterio.open(mosaic) as ds:
        b02, b03, b04, b08, scl = (ds.read(i + 1).astype("float32") for i in range(5))
        prof = ds.profile.copy()
        prof.update(count=1, dtype="uint8", nodata=255)
    valid = (b02 > 0) & (b03 > 0) & (b04 > 0) & (b08 > 0)
    # SCL: 1 saturated, 2 dark, 3 cloud shadow, 4 vegetation, 5 bare, 6 water,
    # 7 unclassified, 8/9 cloud, 10 thin cirrus, 11 snow
    scl_water = np.isin(scl, [6]) & valid
    usable = valid & np.isin(scl, [2, 4, 5, 6])
    ndwi = np.where(valid, (b03.astype("float32") - b08) / np.maximum(b03 + b08, 1.0), -1.0)
    ndwi_water = usable & (ndwi > 0.0)
    log(f"valid {valid.mean():.3f} | SCL water {scl_water.mean():.4f} | "
        f"NDWI>0 on usable {ndwi_water.mean():.4f} | usable {usable.mean():.3f}")
    water = scl_water | ndwi_water
    from scipy import ndimage as ndi
    water = ndi.binary_closing(water, np.ones((3, 3)))
    lab, n = ndi.label(water)
    if n:
        sizes = np.bincount(lab.ravel())
        small = np.isin(lab, np.where(sizes < 20)[0])
        water &= ~small
        log(f"dropped {int(small.sum())} px in {int((sizes < 20).sum())} small components")
    out = np.where(valid, water.astype("uint8"), 255).astype("uint8")
    tmp = str(dst) + ".part"
    with rasterio.open(tmp, "w", **prof) as o:
        o.write(out, 1)
    os.replace(tmp, dst)
    log(f"wrote {dst}: water fraction of valid = {water.sum() / valid.sum():.4f}, "
        f"area {water.sum() * PIX_AREA_M2 / 1e6:.1f} km2")
    return dst


# --------------------------------------------------------------------------- model
def load_model():
    import torch
    import yaml
    sys.path.insert(0, str(UE))
    from unet_fusion import models as umodes
    cfg_path = UE / "configs" / "concat.yaml"
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    run = UE / "outputs" / "concat" / "20261126_235633"
    with open(run / "tuning" / "selected_model.json", encoding="utf-8") as fh:
        sel = json.load(fh)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = umodes.make_model(cfg)
    ckpt = torch.load(run / "weights" / "best_val_iou.pt", map_location=device,
                      weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    log(f"model {info['name']} {info['n_parameters']} params on {device}; "
        f"threshold {sel['threshold']}")
    return torch, umodes, cfg, float(sel["threshold"]), model, device


def stretch_tile(a: np.ndarray, lo=2.0, hi=98.0) -> np.ndarray:
    out = np.empty_like(a, dtype="uint8")
    for k in range(a.shape[0]):
        v = a[k]
        nz = v[v > 0]
        if nz.size < 16:
            out[k] = 0
            continue
        p1, p2 = np.percentile(nz, [lo, hi])
        if p2 <= p1:
            p2 = p1 + 1
        out[k] = np.clip((v.astype("float32") - p1) * (255.0 / (p2 - p1)), 0, 255).astype("uint8")
    return out


def infer(opt_path: Path, sar_path: Path, tag: str, order: str = "rgb") -> Path:
    dst = DERIVED / (f"prob_{tag}" + ("" if order == "rgb" else f"_{order}") + ".tif")
    if dst.exists():
        log(f"prob exists: {dst}")
        return dst
    torch, umodes, cfg, thr, model, device = load_model()
    norm = float(cfg["model"]["input_norm"])
    with rasterio.open(opt_path) as o, rasterio.open(sar_path) as s:
        h, w = o.height, o.width
        prof = o.profile.copy()
        prof.update(count=1, dtype="float32", nodata=-1.0)
        sar = s.read(1)
        acc = np.zeros((h, w), dtype="float32")
        wgt = np.zeros((h, w), dtype="float32")
        win = np.outer(np.hanning(TILE), np.hanning(TILE)).astype("float32")
        win = np.maximum(win, 1e-3)
        rows = list(range(0, max(h - TILE, 0) + 1, STRIDE))
        cols = list(range(0, max(w - TILE, 0) + 1, STRIDE))
        if rows[-1] + TILE < h:
            rows.append(h - TILE)
        if cols[-1] + TILE < w:
            cols.append(w - TILE)
        log(f"inference grid {len(rows)}x{len(cols)} = {len(rows) * len(cols)} tiles")
        batch, coords, batch_sar = [], [], []
        done = 0

        def flush():
            nonlocal batch, coords, batch_sar, done
            if not batch:
                return
            # batched forward: forward_prob() only accepts one sample, and it would
            # re-apply the /255 normalisation we already applied here.
            ot = torch.from_numpy(np.stack(batch).astype("float32")).to(device) / norm
            st = torch.from_numpy(np.stack(batch_sar).astype("float32")).to(device) / norm
            with torch.no_grad():
                x = umodes.concat_input(cfg, ot, st)
                p = torch.sigmoid(model(x)).squeeze(1).float().cpu().numpy()
            for (r, c), prob in zip(coords, p):
                acc[r:r + TILE, c:c + TILE] += prob * win
                wgt[r:r + TILE, c:c + TILE] += win
            done += len(batch)
            if done % 120 == 0:
                log(f"  {done} tiles")
            batch, coords, batch_sar = [], [], []

        for r in rows:
            for c in cols:
                a = o.read(READ_ORDER[order], window=((r, r + TILE), (c, c + TILE)))
                if a.shape[1] != TILE or a.shape[2] != TILE:
                    raise RuntimeError(f"short tile at {r},{c}: {a.shape}")
                batch.append(stretch_tile(a))
                batch_sar.append(sar[r:r + TILE, c:c + TILE])
                coords.append((r, c))
                if len(batch) >= 16:
                    flush()
        flush()
        prob = np.where(wgt > 0, acc / np.maximum(wgt, 1e-6), -1).astype("float32")
    tmp = str(dst) + ".part"
    with rasterio.open(tmp, "w", **prof) as o:
        o.write(prob, 1)
    os.replace(tmp, dst)
    v = prob[prob >= 0]
    log(f"wrote {dst}: prob p50/p90/p99 = {np.percentile(v, [50, 90, 99]).round(3)}, "
        f"frac>thr = {float((v > thr).mean()):.4f}")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["mosaic", "water", "infer", "all"])
    ap.add_argument("--primary", default=str(P3 / "s2_l2a" / "S2L2A_20260531_EPSG32649_10m.tif"))
    ap.add_argument("--fill", default=str(P3 / "s2_l2a" / "S2L2A_20260409_EPSG32649_10m.tif"))
    ap.add_argument("--dates", nargs="*", default=["20260716"])
    ap.add_argument("--order", choices=["rgb", "bgr"], default="rgb")
    ap.add_argument("--sar-ref", default=str(DERIVED / "GF3like8bit_20260716_VV.tif"))
    ap.add_argument("--sar-suffix", default="",
                    help="e.g. _ml3 to use the 3x3 multilooked GF-3-like DN stack")
    args = ap.parse_args()

    mosaic = None
    if args.stage in ("mosaic", "water", "all"):
        mosaic = build_mosaic(Path(args.primary), Path(args.fill), Path(args.sar_ref))
    if args.stage in ("water", "all"):
        build_prewater(mosaic or DERIVED / "optical_pre_32649_10m.tif")
    if args.stage in ("infer", "all"):
        mosaic = mosaic or DERIVED / "optical_pre_32649_10m.tif"
        for d in args.dates:
            sar = DERIVED / f"GF3like8bit_{d}_VV{args.sar_suffix}.tif"
            if not sar.exists():
                raise SystemExit(f"missing {sar}: run analysis/gf3_s1_mapping.py first")
            infer(mosaic, sar, d + args.sar_suffix, args.order)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Shared plumbing for the P2 intensity pipeline (mirrors the land-cover
pipeline's common.py; each delivery directory is self-contained).

  * read-only reuse of p1-unet-fusion/unet_fusion via sys.path;
  * split-CSV loading + hard validation (684/160/156 in full mode);
  * prediction-mask loading with strict checks (missing mask in full mode is a
    hard error - never invented, never re-trained);
  * synthetic masks for smoke runs (label + fixed-seed flips, NOT OFFICIAL);
  * NOT_OFFICIAL marking rules.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger("intensity")

PRED_TEMPLATE = "pred_{id}.npy"

NOT_OFFICIAL_RULES = (
    "NOT OFFICIAL iff: smoke=true | split.allow_subset=true | "
    "pred_masks.source=synthetic | threshold calibration degenerate (fallback "
    "placeholder constants used)"
)


def ensure_paths(delivery_dir: Path, cfg: dict) -> Path:
    s = str(delivery_dir)
    if s not in sys.path:
        sys.path.insert(0, s)
    unet_root = cfg.get("unet_fusion_root")
    unet_root = Path(unet_root) if unet_root else delivery_dir.parent / "p1-unet-fusion"
    unet_root = unet_root.resolve()
    if not (unet_root / "unet_fusion").is_dir():
        raise SystemExit(
            f"cannot find the read-only p1-unet-fusion package under {unet_root}\n"
            "set unet_fusion_root in the config (default: <workspace>/p1-unet-fusion)"
        )
    if str(unet_root) not in sys.path:
        sys.path.insert(0, str(unet_root))
    return unet_root


def load_split_validated(cfg: dict, log) -> tuple[dict[int, str], bool]:
    from unet_fusion import split_io

    csv_path = Path(cfg["split"]["split_csv"])
    if not csv_path.exists():
        raise SystemExit(
            f"split CSV not found: {csv_path}\n"
            "The official spatial_split.csv lives on the work computer at\n"
            "  D:/Grok_working_space/apmcm-26/p1-sar-baseline/outputs/run_20261126_180431/split/spatial_split.csv\n"
            "It is NEVER re-created; point split.split_csv at it (or at a smoke subset CSV)."
        )
    split_of_id = split_io.load_split_csv(csv_path)
    ids = sorted(split_of_id)
    smoke = bool(cfg.get("smoke", False)) or bool(cfg["split"].get("allow_subset", False))
    split_io.validate_split(cfg, split_of_id, ids, smoke, csv_path)
    return split_of_id, smoke


def ids_for_splits(split_of_id: dict[int, str], splits: list[str]) -> dict[str, list[int]]:
    return {s: sorted(i for i, sp in split_of_id.items() if sp == s) for s in splits}


def build_dataset(cfg: dict, ids: list[int]):
    from unet_fusion import io_data

    d = dict(cfg["data"])
    d["sample_ids"] = [int(x) for x in ids]
    d["ram_cache"] = bool(d.get("ram_cache", False))
    return io_data.FusionDataset({"data": d, "georef": dict(cfg["georef"])})


def anomaly_flag(cfg: dict, pid: int) -> tuple[bool, str]:
    if pid in cfg["data"].get("known_anomaly_ids", []):
        return True, cfg["data"].get("anomaly_notes", {}).get(pid, "")
    return False, ""


def make_synthetic_pred(label: np.ndarray, pid: int, seed: int, flip_p: float) -> np.ndarray:
    rng = np.random.default_rng(np.int64(seed) * 1_000_003 + int(pid))
    flips = rng.random(label.shape) < float(flip_p)
    return (np.asarray(label, dtype=bool) ^ flips).astype(np.uint8)


def load_pred_mask_file(mask_dir: Path, pid: int) -> np.ndarray:
    p = mask_dir / PRED_TEMPLATE.format(id=pid)
    if not p.exists():
        raise SystemExit(f"pred mask file not found: {p}")
    arr = np.load(p)
    if arr.ndim != 2 or arr.shape != (256, 256):
        raise SystemExit(f"pred mask {p} has shape {arr.shape}, expected (256, 256)")
    if not np.isin(arr, [0, 1]).all():
        raise SystemExit(f"pred mask {p} has values outside {{0, 1}}")
    return arr.astype(np.uint8)


def resolve_pred_masks(cfg: dict, split_name: str, ids: list[int], out_dir: Path,
                       smoke: bool, label_getter) -> dict[int, np.ndarray]:
    source = cfg["pred_masks"]["source"]
    if source == "synthetic":
        if not smoke:
            raise SystemExit(
                "pred_masks.source=synthetic is allowed in SMOKE runs only. "
                "For a full run set source=model and point dir_template at the "
                "exported concat-model eval/{split}/pred_masks directory."
            )
        mask_dir = out_dir / "pred_masks_synthetic" / split_name
        mask_dir.mkdir(parents=True, exist_ok=True)
        syn = cfg["pred_masks"]["synthetic"]
        masks: dict[int, np.ndarray] = {}
        for pid in ids:
            label = label_getter(pid)
            if label is None:
                continue
            m = make_synthetic_pred(label, pid, int(syn["seed"]), float(syn["flip_p"]))
            np.save(mask_dir / PRED_TEMPLATE.format(id=pid), m)
            masks[pid] = m
        log.warning(
            "pred masks are SYNTHETIC (label + fixed-seed %.3g flips, seed %d) - "
            "NOT model output, every artifact is NOT OFFICIAL",
            float(syn["flip_p"]), int(syn["seed"]),
        )
        return masks

    mask_dir = Path(str(cfg["pred_masks"]["dir_template"]).format(split=split_name))
    masks = {}
    for pid in ids:
        try:
            masks[pid] = load_pred_mask_file(mask_dir, pid)
        except SystemExit as e:
            raise SystemExit(
                f"{e}\n"
                "The concat-model pred_masks are missing/not yet exported for split "
                f"'{split_name}' (expected under {mask_dir}).\n"
                "This pipeline reads exported masks ONLY: it never invents masks and "
                "never re-trains or re-runs inference.\n"
                "Export the masks first (concat model, evaluate.save_pred_masks: true), "
                "then point pred_masks.dir_template at the eval/{split}/pred_masks "
                "directory and re-run."
            ) from None
    return masks


def write_not_official_txt(path: Path, reasons: list[str]) -> None:
    from unet_fusion import utils

    utils.write_text(
        path,
        utils.NOT_OFFICIAL_BANNER + "\n\nMarking rule:\n" + NOT_OFFICIAL_RULES
        + "\n\nThis run is NOT OFFICIAL because:\n"
        + "\n".join(f"  - {r}" for r in reasons) + "\n",
    )

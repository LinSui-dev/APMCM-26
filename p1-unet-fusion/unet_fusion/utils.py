"""Small helpers: logging, csv/json writers, timestamps, seeds, device."""
from __future__ import annotations

import csv
import json
import logging
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

NOT_OFFICIAL_BANNER = (
    "=" * 72 + "\n"
    "NOT OFFICIAL RESULTS\n"
    "This is a SMOKE run on a small subset of patches. The numbers below are\n"
    "for pipeline verification only and must NOT be used as formal results.\n"
    + "=" * 72
)


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def fmt(x, n: int = 6) -> str:
    return f"{float(x):.{n}f}"


def setup_logging(log_path: Path | None, name: str = "unet_fusion") -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt_ = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt_)
    log.addHandler(sh)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt_)
        log.addHandler(fh)
    return log


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def write_text(path: Path, s: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(s, encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def pick_device(cfg: dict, log: logging.Logger):
    import torch

    choice = str(cfg["train"].get("device", "auto")).lower()
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("train.device=cuda but CUDA is not available on this machine")
        return torch.device("cuda")
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        log.info("CUDA available: using GPU %s", torch.cuda.get_device_name(0))
    else:
        dev = torch.device("cpu")
        log.info("CUDA not available: using CPU")
    return dev

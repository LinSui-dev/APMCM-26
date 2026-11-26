"""Small shared helpers: logging, timestamps, CSV/JSON writing."""
from __future__ import annotations

import csv
import json
import logging
import sys
import time
from pathlib import Path

log = logging.getLogger("sar_baseline")


def now_ts() -> str:
    """Timestamp used in run-directory names: YYYYmmdd_HHMMSS."""
    return time.strftime("%Y%m%d_%H%M%S")


def setup_logging(log_file: Path | None, verbose: bool = False) -> None:
    """Console + optional file logging.

    The console handler is made tolerant of narrow Windows code pages
    (cp936) by replacing undecodable characters; log files are UTF-8.
    """
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.handlers.clear()

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        root.addHandler(fh)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write a list of dict rows to a CSV file (always UTF-8)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    log.info("wrote %s (%d rows)", path, len(rows))


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    log.info("wrote %s", path)


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    log.info("wrote %s", path)


def fmt(x, nd: int = 6) -> str:
    """Format a float for CSV/JSON output, tolerant of None/NaN."""
    if x is None:
        return ""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != v:  # NaN
        return ""
    return f"{v:.{nd}f}"

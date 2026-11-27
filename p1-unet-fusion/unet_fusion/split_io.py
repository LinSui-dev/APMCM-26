"""Loading and validating the EXISTING spatial split CSV.

This pipeline never re-creates a split. The default CSV is the SAR baseline's
spatial split (684 train / 160 val / 156 test). At startup:

  * the file must exist;
  * in a FULL run the train/val/test counts must match
    split.expected_counts exactly, otherwise the pipeline exits with an error
    (no silent re-splitting);
  * in a SMOKE run (or with split.allow_subset) a subset CSV is allowed: the
    counts are logged instead of checked and ids missing from the CSV are
    skipped, with every artifact marked NOT OFFICIAL;
  * the split assignment of every known-anomaly id is read from the CSV,
    logged, compared against data.anomaly_expected_split and warned about on
    mismatch (labels are never changed and the patches are never removed).
"""
from __future__ import annotations

import csv
import logging
from collections import Counter
from pathlib import Path

log = logging.getLogger("unet_fusion")


def load_split_csv(path: str | Path) -> dict[int, str]:
    path = Path(path)
    split_of_id: dict[int, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split_of_id[int(row["id"])] = row["split"]
    return split_of_id


def validate_split(cfg: dict, split_of_id: dict[int, str], ids: list[int],
                   smoke: bool, csv_path: Path) -> list[int]:
    """Check the loaded split against the expected counts / coverage.

    Returns the ids that are MISSING from the CSV. In full mode a non-empty
    missing list raises; in subset/smoke mode the missing ids are skipped
    (with a warning). Raises SystemExit on a count mismatch in full mode.
    """
    counts = Counter(split_of_id.values())
    expected = {k: int(v) for k, v in cfg["split"]["expected_counts"].items()}
    allow_subset = bool(smoke) or bool(cfg["split"].get("allow_subset", False))
    missing = [i for i in ids if i not in split_of_id]

    log.info("split CSV: %s", csv_path)
    log.info("split counts in CSV: %s", dict(counts))

    if not allow_subset:
        got = {k: counts.get(k, 0) for k in expected}
        if got != expected:
            raise SystemExit(
                f"SPLIT CHECK FAILED: {csv_path}\n"
                f"  expected counts {expected} (684 train / 160 val / 156 test)\n"
                f"  but the CSV has   {got}\n"
                "Refusing to continue: the split must be reused, never re-created.\n"
                "If this is intentional (smoke run on a subset), set smoke: true or\n"
                "split.allow_subset: true in the config - such runs are marked NOT OFFICIAL."
            )
        if missing:
            raise SystemExit(
                f"SPLIT CHECK FAILED: {csv_path} does not cover {len(missing)} of the "
                f"requested ids (first few: {missing[:5]}). In a full run every id must "
                "be present in the split CSV."
            )
        log.info("split check OK: counts match %s", expected)
    else:
        log.warning(
            "SUBSET/SMOKE MODE: the 684/160/156 count check is bypassed. "
            "Results of this run are NOT official."
        )
        if missing:
            log.warning("%d requested ids are missing from the split CSV and will be "
                        "skipped (first few: %s)", len(missing), missing[:5])

    # Known-anomaly placement, read from the CSV itself (never assumed).
    anomaly_ids = sorted(int(x) for x in cfg["data"].get("known_anomaly_ids", []))
    expected_split = cfg["data"].get("anomaly_expected_split", {})
    for aid in anomaly_ids:
        actual = split_of_id.get(aid)
        exp = expected_split.get(aid)
        log.info("anomaly id %d: split in CSV = %s (expected: %s)", aid, actual, exp)
        if exp and actual != exp:
            log.warning(
                "anomaly id %d is in '%s' but data.anomaly_expected_split says '%s' - "
                "check the CSV / the anomaly list. The patch is kept and flagged only.",
                aid, actual, exp,
            )
    return missing

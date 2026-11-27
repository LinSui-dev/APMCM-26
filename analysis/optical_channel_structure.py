"""Resolve the channel layout of the pre-disaster optical stack.

The stack is RGBA-encoded uint8 with four channels whose identity is undocumented; the
4th channel behaves like near-infrared (strong water absorption).  Two plausible layouts
exist for the first three: R,G,B or B,G,R.  This script measures the pooled inter-channel
correlation structure of the training stack (after per-patch standardisation, so the
per-patch contrast stretch cannot dominate) and compares it with the same structure
computed from true Sentinel-2 L2A bands once they are available.

Output: analysis/optical_channel_structure.json
"""
from __future__ import annotations

import io
import json
import os
import zipfile

import numpy as np
from PIL import Image

ROOT = r"D:\Grok_working_space\apmcm-26"
OPT_ZIP = os.path.join(ROOT, "Problem A Dataset 2", "Problem A Dataset 2", "Dataset",
                       "pre-disaster optical images.zip")
OUT = os.path.join(ROOT, "analysis", "optical_channel_structure.json")
N_SAMPLE = 300


def index_zip(path: str) -> dict[int, str]:
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            stem = os.path.basename(name).rsplit(".", 1)[0]
            digits = "".join(ch for ch in stem if ch.isdigit())
            if len(digits) >= 4:
                out[int(digits[-4:])] = name
    return out


def corr_structure(stack: np.ndarray) -> dict:
    """stack: (n, c, h, w) -> standardised per patch, pooled correlation matrix."""
    n, c = stack.shape[:2]
    flat = stack.reshape(n, c, -1).astype("float64")
    mu = flat.mean(axis=2, keepdims=True)
    sd = flat.std(axis=2, keepdims=True)
    sd[sd == 0] = 1.0
    z = ((flat - mu) / sd).reshape(n * c, -1)
    z = z.reshape(n, c, -1).transpose(1, 0, 2).reshape(c, -1)
    m = z - z.mean(axis=1, keepdims=True)
    cov = m @ m.T / m.shape[1]
    d = np.sqrt(np.diag(cov))
    r = cov / np.outer(d, d)
    return {"mean": [float(x) for x in flat.reshape(n, c, -1).mean(axis=(0, 2))],
            "corr": [[float(round(v, 4)) for v in row] for row in r]}


def main() -> None:
    idx = index_zip(OPT_ZIP)
    ids = sorted(idx)[::max(1, len(idx) // N_SAMPLE)][:N_SAMPLE]
    arr = np.zeros((len(ids), 4, 256, 256), dtype="uint8")
    with zipfile.ZipFile(OPT_ZIP) as zf:
        for k, i in enumerate(ids):
            a = np.array(Image.open(io.BytesIO(zf.read(idx[i]))).convert("RGBA"))
            arr[k] = a.transpose(2, 0, 1)
    st = corr_structure(arr)
    st["n_patches"] = len(ids)
    st["channel_means"] = st.pop("mean")
    print("training optical: channel means", [round(v, 1) for v in st["channel_means"]])
    print("corr matrix (per-patch standardised):")
    for row in st["corr"]:
        print("  ", row)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"train_optical": st}, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

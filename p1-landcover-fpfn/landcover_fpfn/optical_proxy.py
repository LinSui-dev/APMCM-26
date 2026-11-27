"""Fixed-seed KMeans clustering of the pre-disaster optical RGB.

This is the FALLBACK land-cover proxy used ONLY when WorldCover is absent and
only in SMOKE runs (in a full run a missing WorldCover raster is a hard error).
The clusters are an OPTICAL CLUSTERING PROXY - cluster ids are NOT land-cover
classes, and every artifact of a run using this path is marked NOT OFFICIAL.

Implemented in pure numpy (k-means++ initialization + Lloyd iterations, best
of n_init by inertia) to avoid a scikit-learn dependency; fully deterministic
for a given seed (the k-means++ and Lloyd steps are seeding-sensitive, so the
cluster NUMBERING may change with k/seed - the tables record the parameters
used). K is configurable in 4..6.
"""
from __future__ import annotations

import numpy as np


def _init_plusplus(feat: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n, d = feat.shape
    centers = np.empty((k, d), feat.dtype)
    centers[0] = feat[int(rng.integers(n))]
    for c in range(1, k):
        d2 = ((feat[:, None, :] - centers[:c][None, :, :]) ** 2).sum(axis=-1).min(axis=1)
        total = d2.sum()
        p = d2 / total if total > 0 else np.full(n, 1.0 / n)
        centers[c] = feat[int(rng.choice(n, p=p))]
    return centers


def _lloyd(feat: np.ndarray, centers: np.ndarray, max_iter: int, tol: float = 1e-4):
    k = centers.shape[0]
    for _ in range(int(max_iter)):
        d2 = ((feat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)  # (n, k)
        labels = d2.argmin(axis=1)
        new = centers.copy()
        for j in range(k):
            m = labels == j
            if m.any():
                new[j] = feat[m].mean(axis=0)
            # empty cluster: keep the old center (deterministic, logged by caller)
        if np.abs(new - centers).max() < tol:
            centers = new
            break
        centers = new
    d2 = ((feat[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
    labels = d2.argmin(axis=1)
    inertia = float(d2[np.arange(feat.shape[0]), labels].sum())
    return labels, inertia


def kmeans_labels(rgb_u8: np.ndarray, k: int, seed: int, max_iter: int = 100,
                  n_init: int = 5) -> np.ndarray:
    """rgb_u8: (H, W, 3) uint8 -> (H, W) int32 cluster ids in [0, k)."""
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) uint8, got {rgb_u8.shape}")
    feat = rgb_u8.reshape(-1, 3).astype(np.float32) / 255.0
    rng = np.random.default_rng(int(seed))
    best_labels, best_inertia = None, np.inf
    for _ in range(int(n_init)):
        centers = _init_plusplus(feat, int(k), rng)
        labels, inertia = _lloyd(feat, centers, max_iter)
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia
    return best_labels.reshape(rgb_u8.shape[0], rgb_u8.shape[1]).astype(np.int32)

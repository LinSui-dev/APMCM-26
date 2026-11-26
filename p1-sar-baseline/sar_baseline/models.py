"""Baseline models for P1.

Priority 1 (default, fully supported): SAR low-gray-value water threshold.
  Candidates: global value thresholds (quantiles of the pooled TRAIN pixel
  distribution), global Otsu, per-image quantiles; optionally followed by
  morphological open/close. In 'val_tuned' mode every candidate is scored on
  the VAL set (IoU / area error) and the best is applied to TEST exactly once.

Priority 2 (optional): pixel classifiers (logistic regression / random
  forest) on SAR gray value + simple neighborhood statistics (mean, std,
  min, max at small windows). Fitted on subsampled TRAIN pixels only.
  CPU-only; the random forest is noticeably slower than the threshold model.

No GPU / deep-learning path is included. The pre-disaster optical images
(before_s2_*) are never read by this baseline.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

log = logging.getLogger("sar_baseline")


def otsu_threshold(hist: np.ndarray) -> int:
    """Global Otsu threshold on a 256-bin histogram (pooled values)."""
    hist = hist.astype(np.float64)
    n = hist.sum()
    if n <= 0:
        return 0
    p = hist / n
    idx = np.arange(len(hist), dtype=np.float64)
    w0 = np.cumsum(p)
    mu = np.cumsum(p * idx)
    mu_t = float((p * idx).sum())
    valid = (w0 > 1e-9) & ((1.0 - w0) > 1e-9)
    var_b = np.zeros_like(w0)
    mu0 = np.divide(mu, w0, out=np.zeros_like(w0), where=w0 > 1e-9)
    mu1 = np.divide(mu_t - mu, 1.0 - w0, out=np.zeros_like(w0), where=(1.0 - w0) > 1e-9)
    var_b[valid] = w0[valid] * (1.0 - w0[valid]) * (mu0[valid] - mu1[valid]) ** 2
    return int(np.argmax(var_b))


def quantiles_from_hist(hist: np.ndarray, qs) -> list[float]:
    """Value quantiles of a 256-bin histogram."""
    hist = hist.astype(np.float64)
    cdf = np.cumsum(hist)
    cdf /= max(cdf[-1], 1.0)
    bins = np.arange(len(hist), dtype=np.float64)
    return [float(v) for v in np.interp(qs, cdf, bins)]


def apply_morph(mask: np.ndarray, mode: str, kernel: int) -> np.ndarray:
    """Binary open/close post-processing (speckle removal / hole filling)."""
    se = np.ones((int(kernel), int(kernel)), dtype=bool)
    if mode == "close_open":
        m = ndimage.binary_closing(mask, structure=se)
        m = ndimage.binary_opening(m, structure=se)
    elif mode == "open_close":
        m = ndimage.binary_opening(mask, structure=se)
        m = ndimage.binary_closing(m, structure=se)
    elif mode in (None, "none"):
        m = mask
    else:
        raise ValueError(f"unknown morphology mode: {mode}")
    return m


class ThresholdModel:
    """SAR low-gray-value threshold. Water = dark = low backscatter values.

    A candidate is {'name', 'thr_type', 'value'}:
      thr_type 'global_value':      flooded if pixel < value
      thr_type 'per_image_quantile': flooded if pixel < quantile(value) of that image
    plus an optional morphological post-processing step.
    """

    def __init__(self, cfg: dict):
        self.tcfg = cfg["model"]["threshold"]
        self.mcfg = cfg["model"]["morphology"]
        self.mode = self.tcfg["mode"]

    # -- candidates -------------------------------------------------------

    def threshold_candidates(self, train_hist: np.ndarray | None) -> list[dict]:
        cands: list[dict] = []
        mode = self.mode
        if mode in ("val_tuned", "global_quantile") and train_hist is not None:
            if mode == "val_tuned":
                g = self.tcfg["grid_quantiles"]
                qs = np.arange(float(g["start"]), float(g["end"]) + float(g["step"]) / 2, float(g["step"]))
                vals = quantiles_from_hist(train_hist, qs)
                for q, v in zip(qs, vals):
                    cands.append({"name": f"global_q{q:.2f}", "thr_type": "global_value", "value": float(v)})
                t = otsu_threshold(train_hist)
                cands.append({"name": "otsu_global", "thr_type": "global_value", "value": float(t)})
                for q in self.tcfg["per_image_quantiles"]:
                    cands.append({"name": f"per_image_q{q:.2f}", "thr_type": "per_image_quantile", "value": float(q)})
            else:
                q = float(self.tcfg["global_quantile"])
                v = quantiles_from_hist(train_hist, [q])[0]
                cands.append({"name": f"global_q{q:.2f}", "thr_type": "global_value", "value": float(v)})
        elif mode == "otsu" and train_hist is not None:
            t = otsu_threshold(train_hist)
            cands.append({"name": "otsu_global", "thr_type": "global_value", "value": float(t)})
        return cands

    def morph_options(self) -> list[tuple[str | None, int]]:
        """(morph_mode, kernel) options to search. mode 'auto' searches
        {none, close_open, open_close} at the configured kernel."""
        mode = self.mcfg["mode"]
        k = int(self.mcfg["kernel"])
        if mode == "auto":
            return [(None, k), ("close_open", k), ("open_close", k)]
        if mode in (None, "none"):
            return [(None, k)]
        return [(mode, k)]

    def apply_threshold(self, img: np.ndarray, cand: dict) -> np.ndarray:
        if cand["thr_type"] == "global_value":
            return img < float(cand["value"])
        if cand["thr_type"] == "per_image_quantile":
            v = float(np.quantile(img, float(cand["value"])))
            return img < v
        raise ValueError(f"unknown threshold type: {cand['thr_type']}")

    def predict(self, img: np.ndarray, params: dict) -> np.ndarray:
        """params: {'thr_type', 'value', 'morph'} (as stored in selected_model.json)."""
        mask = self.apply_threshold(img, params)
        morph = params.get("morph")
        if morph:
            mask = apply_morph(mask, morph, int(self.mcfg["kernel"]))
        return mask


# --------------------------------------------------------------------------
# pixel classifiers (optional)
# --------------------------------------------------------------------------

def compute_features(img: np.ndarray, scales: list[int]) -> np.ndarray:
    """Pixel features: raw gray + neighborhood mean/std/min/max at each
    scale + multi-scale mean difference. Returns (H, W, F) float32."""
    x = img.astype(np.float32)
    feats = [x]
    means = {}
    for s in scales:
        m = ndimage.uniform_filter(x, size=s, mode="reflect")
        means[s] = m
        sq = ndimage.uniform_filter(x * x, size=s, mode="reflect")
        std = np.sqrt(np.clip(sq - m * m, 0.0, None))
        mn = ndimage.grey_erosion(x, size=(s, s), mode="reflect")
        mx = ndimage.grey_dilation(x, size=(s, s), mode="reflect")
        feats.extend([m, std, mn, mx])
    if len(scales) >= 2:
        feats.append(means[scales[0]] - means[scales[1]])
    return np.stack(feats, axis=-1)


class PixelClassifierModel:
    """Pixel-level classifier on SAR gray + simple neighborhood statistics.

    Fit on a stratified subsample of TRAIN pixels (defaults are CPU-friendly;
    the RF variant is slower than LR on 256x256xN pixels).
    """

    def __init__(self, cfg: dict, kind: str):
        if kind not in ("pixel_lr", "pixel_rf"):
            raise ValueError(f"unknown pixel classifier: {kind}")
        self.kind = kind
        self.pcfg = cfg["model"]["pixel_classifier"]
        self.scales = [int(s) for s in self.pcfg["window_scales"]]
        self.seed = int(cfg["split"]["seed"])
        self.morph = self.pcfg.get("morph") or "none"
        self.morph_kernel = int(self.pcfg.get("morph_kernel", 3))
        self.scaler = None
        self.clf = None
        self.fitted = False

    def fit(self, ds, train_ids: list[int]) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler

        cap = int(self.pcfg["max_train_pixels"])
        per_patch = max(2000, cap // max(1, len(train_ids)))
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        rng = np.random.default_rng(self.seed)
        for i in train_ids:
            img = ds.read_sar(i)
            lab = ds.read_label(i)
            if img is None or lab is None:
                continue
            f = compute_features(img, self.scales)
            flat = f.reshape(-1, f.shape[-1])
            y = (lab > 0).ravel()
            pos = np.flatnonzero(y)
            neg = np.flatnonzero(~y)
            n_pos = min(len(pos), max(1, per_patch // 2)) if len(pos) else 0
            n_neg = min(len(neg), per_patch - n_pos) if len(neg) else 0
            if n_pos == 0 and n_neg == 0:
                continue
            pick_pos = rng.choice(pos, size=n_pos, replace=False) if n_pos else np.array([], dtype=int)
            pick_neg = rng.choice(neg, size=n_neg, replace=False) if n_neg else np.array([], dtype=int)
            pick = np.concatenate([pick_pos, pick_neg])
            xs.append(flat[pick])
            ys.append(y[pick])
        if not xs:
            raise RuntimeError("pixel classifier: no train pixels available")
        X = np.vstack(xs)
        Y = np.concatenate(ys)
        if len(X) > cap:  # final safety cap, stratified
            pos = np.flatnonzero(Y)
            neg = np.flatnonzero(~Y)
            n_pos = min(len(pos), max(1, cap // 2))
            n_neg = min(len(neg), cap - n_pos)
            keep = np.concatenate([
                rng.choice(pos, size=n_pos, replace=False) if n_pos else np.array([], dtype=int),
                rng.choice(neg, size=n_neg, replace=False) if n_neg else np.array([], dtype=int),
            ])
            X, Y = X[keep], Y[keep]
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        if self.kind == "pixel_lr":
            params = dict(self.pcfg["lr"])
            params.setdefault("random_state", self.seed)
            self.clf = LogisticRegression(**params).fit(Xs, Y)
        else:
            params = dict(self.pcfg["rf"])
            params.setdefault("random_state", self.seed)
            params["n_jobs"] = params.get("n_jobs", -1)
            self.clf = RandomForestClassifier(**params).fit(Xs, Y)
        self.fitted = True
        log.info("%s fitted on %d train pixels (%d positive)", self.kind, len(X), int(Y.sum()))

    def predict(self, img: np.ndarray, params: dict | None = None) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("pixel classifier not fitted yet (run the tune step first)")
        f = compute_features(img, self.scales)
        X = self.scaler.transform(f.reshape(-1, f.shape[-1]))
        mask = self.clf.predict(X).reshape(f.shape[:2]).astype(bool)
        if self.morph and self.morph != "none":
            mask = apply_morph(mask, self.morph, self.morph_kernel)
        return mask


def make_model(cfg: dict):
    name = cfg["model"]["name"]
    if name == "threshold":
        return ThresholdModel(cfg)
    if name in ("pixel_lr", "pixel_rf"):
        return PixelClassifierModel(cfg, name)
    raise ValueError(f"unknown model name: {name}")

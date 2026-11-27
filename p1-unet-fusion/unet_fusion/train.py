"""Training + threshold selection for the two U-Nets.

Discipline (same as the SAR baseline):
  * model weights are fitted on TRAIN only;
  * the binarization threshold is selected on VAL (never accuracy);
  * TEST is evaluated exactly once, at the end, by evaluate.py;
  * early stopping watches the VAL pooled IoU at threshold 0.5.

Written artifacts (inside the run dir):
    weights/best_val_iou.pt            best VAL-IoU checkpoint
    train_history.csv                  per-epoch losses / val IoU / lr / time
    train_curves.png                   loss + val IoU curves
    tuning/threshold_tuning_val.csv    every candidate threshold scored on VAL
    tuning/selected_model.json         best threshold + its VAL metrics
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import metrics, utils
from .georef import one_pixel_area_m2
from .models import forward_prob, make_model, concat_input

log = logging.getLogger("unet_fusion")


# --------------------------------------------------------------------------
# data loader
# --------------------------------------------------------------------------

class PatchDataset(Dataset):
    """Torch dataset over patch ids. Reads via FusionDataset (which RAM-caches
    decoded arrays). Augmentation = h/v flips + 90-degree rotations, applied
    with the SAME transform to optical, SAR and label so the within-patch
    pixel alignment is never broken (georeferencing is only used at eval
    time on the un-augmented originals)."""

    def __init__(self, ds, ids: list[int], augment: bool = False, seed: int = 0):
        self.ds = ds
        self.ids = sorted(ids)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.ids)

    @staticmethod
    def _aug(rng: np.random.Generator, *arrays):
        out = list(arrays)
        if rng.random() < 0.5:
            out = [np.flip(a, -1) for a in out]
        if rng.random() < 0.5:
            out = [np.flip(a, -2) for a in out]
        k = int(rng.integers(0, 4))
        if k:
            out = [np.rot90(a, k, axes=(-2, -1)) for a in out]
        return out

    def __getitem__(self, idx: int):
        i = self.ids[idx]
        opt = self.ds.read_optical(i)
        sar = self.ds.read_sar(i)
        lab = self.ds.read_label(i)
        if opt is None or sar is None or lab is None:
            raise RuntimeError(f"patch {i} has missing data (pre-filter should have removed it)")
        if self.augment:
            opt, sar, lab = self._aug(self.rng, opt, sar, lab)
        norm = float(self.ds.cfg["model"]["input_norm"])
        opt_t = torch.from_numpy(np.ascontiguousarray(opt, dtype=np.float32) / norm)
        sar_t = torch.from_numpy(np.ascontiguousarray(sar, dtype=np.float32) / norm).unsqueeze(0)
        lab_t = torch.from_numpy(np.ascontiguousarray(lab, dtype=np.float32)).unsqueeze(0)
        return opt_t, sar_t, lab_t


def bce_dice_loss(logits: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    """L = BCE(logits, y) + (1 - soft Dice); soft Dice is differentiable and
    stable for the all-zero-label patches (they are valid samples, never
    dropped)."""
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum(dim=(1, 2, 3))
    union = p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + eps) / (union + eps)
    return bce + (1.0 - dice).mean()


def compute_loss(cfg: dict, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    eps = float(cfg["train"]["dice_eps"])
    kind = cfg["train"]["loss"]
    if kind == "bce_dice":
        return bce_dice_loss(logits, y, eps)
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(logits, y)
    if kind == "dice":
        p = torch.sigmoid(logits)
        inter = (p * y).sum(dim=(1, 2, 3))
        union = p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))
        dice = (2.0 * inter + eps) / (union + eps)
        return (1.0 - dice).mean()
    raise ValueError(f"unknown train.loss: {kind}")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _pooled_iou(probs: list[np.ndarray], labels: list[np.ndarray], thr: float) -> float:
    tp = fp = fn = 0
    for p, y in zip(probs, labels):
        m = p > thr
        tp += int(np.logical_and(m, y > 0).sum())
        fp += int(np.logical_and(m, y <= 0).sum())
        fn += int(np.logical_and(~m, y > 0).sum())
    denom = tp + fp + fn
    return (tp / denom) if denom else 1.0


def _collect_predictions(model, cfg, ds, ids, device):
    """Forward every id once; returns (probs, labels, valid_ids)."""
    probs, labels, ok = [], [], []
    for i in ids:
        opt = ds.read_optical(i)
        sar = ds.read_sar(i)
        lab = ds.read_label(i)
        if opt is None or sar is None or lab is None:
            continue
        p = forward_prob(model, cfg, torch.from_numpy(np.ascontiguousarray(opt, dtype=np.float32)),
                         torch.from_numpy(np.ascontiguousarray(sar, dtype=np.float32)), device)
        probs.append(p.numpy())
        labels.append(lab.astype(np.uint8))
        ok.append(i)
    return probs, labels, ok


# --------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------

def run_training(cfg: dict, run_dir: Path, ds, ids: list[int], split_map: dict[int, str]) -> dict:
    train_ids = [i for i in ids if split_map.get(i) == "train"]
    val_ids = [i for i in ids if split_map.get(i) == "val"]
    if not train_ids:
        raise RuntimeError("no train patches in the split - cannot train")
    if not val_ids:
        raise RuntimeError("no val patches in the split - cannot early-stop or tune the threshold")

    utils.set_seed(int(cfg["train"]["seed"]))
    device = utils.pick_device(cfg, log)
    model, info = make_model(cfg)
    model = model.to(device)
    log.info("model: %s | %d parameters | input: %d optical ch + %d SAR ch",
             info["name"], info["n_parameters"], info["in_optical_channels"], info["in_sar_channels"])

    # Pre-check availability once (also warms the RAM cache if enabled).
    def _available(lst):
        out = []
        for i in lst:
            if ds.read_optical(i) is None or ds.read_sar(i) is None or ds.read_label(i) is None:
                log.warning("id %d: some input missing - skipped in training", i)
            else:
                out.append(i)
        return out

    t0 = time.time()
    train_ids = _available(train_ids)
    val_ids = _available(val_ids)
    log.info("train: %d patches, val: %d patches (availability check %.1f s)",
             len(train_ids), len(val_ids), time.time() - t0)

    batch = int(cfg["train"]["batch_size"])
    train_loader = DataLoader(
        PatchDataset(ds, train_ids, augment=bool(cfg["train"]["augment"]), seed=int(cfg["train"]["seed"])),
        batch_size=batch, shuffle=True, num_workers=int(cfg["train"]["num_workers"]), drop_last=False,
    )
    val_loader = DataLoader(
        PatchDataset(ds, val_ids, augment=False),
        batch_size=batch, shuffle=False, num_workers=int(cfg["train"]["num_workers"]),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["train"]["lr"]),
                                 weight_decay=float(cfg["train"]["weight_decay"]))
    epochs = int(cfg["train"]["epochs"])
    patience = int(cfg["train"]["early_stop_patience"])
    best_iou, best_epoch, wait = -1.0, -1, 0
    history: list[dict] = []
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_path = weights_dir / "best_val_iou.pt"

    log.info("training for up to %d epochs (batch %d, lr %g, loss %s, augment %s, "
             "early stop patience %d on VAL pooled IoU @ 0.5)",
             epochs, batch, cfg["train"]["lr"], cfg["train"]["loss"], cfg["train"]["augment"], patience)

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        train_loss = 0.0
        n_batches = 0
        for opt_b, sar_b, lab_b in train_loader:
            opt_b, sar_b, lab_b = opt_b.to(device), sar_b.to(device), lab_b.to(device)
            optimizer.zero_grad()
            if cfg["model"]["name"] == "concat":
                x = concat_input(cfg, opt_b, sar_b)
                logits = model(x)
            else:
                logits = model(opt_b, sar_b)
            loss = compute_loss(cfg, logits, lab_b)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())
            n_batches += 1
        train_loss = train_loss / max(n_batches, 1)

        model.eval()
        val_loss = 0.0
        n_vb = 0
        with torch.no_grad():
            for opt_b, sar_b, lab_b in val_loader:
                opt_b, sar_b, lab_b = opt_b.to(device), sar_b.to(device), lab_b.to(device)
                if cfg["model"]["name"] == "concat":
                    logits = model(concat_input(cfg, opt_b, sar_b))
                else:
                    logits = model(opt_b, sar_b)
                val_loss += float(compute_loss(cfg, logits, lab_b).item())
                n_vb += 1
        val_loss = val_loss / max(n_vb, 1)

        probs, labels, _ = _collect_predictions(model, cfg, ds, val_ids, device)
        val_iou = _pooled_iou(probs, labels, 0.5)
        ep_sec = time.time() - ep_t0
        improved = val_iou > best_iou + 1e-6
        if improved:
            best_iou, best_epoch, wait = val_iou, epoch, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                        "val_pooled_iou_0.5": float(val_iou), "model_info": info,
                        "seed": int(cfg["train"]["seed"])}, best_path)
        else:
            wait += 1
        history.append({"epoch": epoch, "train_loss": utils.fmt(train_loss, 6),
                        "val_loss": utils.fmt(val_loss, 6),
                        "val_pooled_iou_0.5": utils.fmt(val_iou, 6),
                        "lr": cfg["train"]["lr"], "improved": int(improved),
                        "seconds": utils.fmt(ep_sec, 2)})
        log.info("epoch %3d/%d | train_loss %.4f | val_loss %.4f | val IoU@0.5 %.4f %s | %.1f s",
                 epoch, epochs, train_loss, val_loss, val_iou, "*" if improved else "", ep_sec)
        if wait >= patience:
            log.info("early stop: no val-IoU improvement for %d epochs (best epoch %d, IoU %.4f)",
                     patience, best_epoch, best_iou)
            break

    if best_epoch < 0:
        raise RuntimeError("training did not produce any checkpoint")

    utils.write_csv(run_dir / "train_history.csv",
                    ["epoch", "train_loss", "val_loss", "val_pooled_iou_0.5", "lr", "improved", "seconds"],
                    history)
    _plot_curves(run_dir / "train_curves.png", history)

    # -- threshold selection on VAL (the binarization threshold is a
    #    hyperparameter; it is chosen on val, never on test) -----------------
    log.info("reloading best checkpoint (epoch %d, val IoU@0.5 %.4f)", best_epoch, best_iou)
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    t0 = time.time()
    probs, labels, val_ok = _collect_predictions(model, cfg, ds, val_ids, device)
    g = cfg["train"]["threshold_grid"]
    cands = [round(float(t), 4) for t in np.arange(g["start"], g["end"] + 1e-9, g["step"])]
    cands = [t for t in cands if t < 1.0]
    if not cands:
        raise RuntimeError("threshold grid produced no candidates")
    log.info("tuning binarization threshold on %d VAL patches over %d candidates",
             len(probs), len(cands))

    # per-patch confusion and area errors for every candidate
    n_val, n_cand = len(probs), len(cands)
    tp = np.zeros((n_val, n_cand), dtype=np.int64)
    fp = np.zeros((n_val, n_cand), dtype=np.int64)
    fn = np.zeros((n_val, n_cand), dtype=np.int64)
    errs = np.zeros((n_val, n_cand))
    rels = np.zeros((n_val, n_cand))
    for j, i in enumerate(val_ok):
        lab = labels[j]
        y = lab > 0
        g_sar = ds.read_georef(i, "sar")
        g_lab = ds.read_georef(i, "label")
        areas_sar = ds.row_areas(i, "sar")
        areas_lab = ds.row_areas(i, "label")
        if g_sar is None or g_lab is None or areas_sar is None or areas_lab is None:
            log.warning("id %d: georef missing - excluded from threshold tuning", i)
            continue
        true_area = float(y.sum(axis=1) @ areas_lab)
        one_px = one_pixel_area_m2(g_sar)
        for k, t in enumerate(cands):
            m = probs[j] > t
            tp[j, k] = int(np.logical_and(m, y).sum())
            fp[j, k] = int(np.logical_and(m, ~y).sum())
            fn[j, k] = int(np.logical_and(~m, y).sum())
            pred_area = float(m.sum(axis=1) @ areas_sar)
            e = pred_area - true_area
            errs[j, k] = e
            rels[j, k] = e / max(true_area, one_px)

    rows = []
    for k, t in enumerate(cands):
        tpk, fpk, fnk = tp[:, k].sum(), fp[:, k].sum(), fn[:, k].sum()
        denom = tpk + fpk + fnk
        pooled_iou = tpk / denom if denom else 1.0
        pos = tpk + fnk
        prec = tpk / (tpk + fpk) if (tpk + fpk) else 1.0
        rec = tpk / pos if pos else 1.0
        pooled_f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_f1 = []
        for j in range(n_val):
            pm = metrics.pixel_metrics(int(tp[j, k]), int(fp[j, k]), int(fn[j, k]), 0)
            per_f1.append(pm["f1"])
        e = errs[:, k]
        r = rels[:, k]
        rows.append({
            "candidate": f"prob_{t:.2f}",
            "threshold": utils.fmt(t, 4),
            "val_n_patches": n_val,
            "val_pooled_iou": utils.fmt(pooled_iou, 6),
            "val_pooled_f1": utils.fmt(pooled_f1, 6),
            "val_macro_f1": utils.fmt(float(np.mean(per_f1)), 6),
            "val_mean_signed_err_m2": utils.fmt(float(e.mean()), 3),
            "val_mae_m2": utils.fmt(float(np.abs(e).mean()), 3),
            "val_rmse_m2": utils.fmt(float(np.sqrt(np.mean(e ** 2))), 3),
            "val_mean_rel_err": utils.fmt(float(r.mean()), 6),
            "val_mean_abs_rel_err": utils.fmt(float(np.abs(r).mean()), 6),
        })
    tuning_dir = run_dir / "tuning"
    utils.write_csv(tuning_dir / "threshold_tuning_val.csv",
                    ["candidate", "threshold", "val_n_patches", "val_pooled_iou",
                     "val_pooled_f1", "val_macro_f1", "val_mean_signed_err_m2", "val_mae_m2",
                     "val_rmse_m2", "val_mean_rel_err", "val_mean_abs_rel_err"], rows)

    crit = cfg["train"]["select_on"]
    if crit == "area_mae":
        best_idx = int(np.argmin(np.abs(errs).mean(axis=0)))
    elif crit == "iou_macro":
        best_idx = max(range(n_cand), key=lambda k: rows[k]["val_pooled_f1"])
    else:  # iou (main criterion)
        best_idx = max(range(n_cand), key=lambda k: rows[k]["val_pooled_iou"])
    best_thr = cands[best_idx]
    sel = rows[best_idx]
    selected = {
        "model": cfg["model"]["name"],
        "threshold": float(best_thr),
        "select_on": crit,
        "n_parameters": info["n_parameters"],
        "base_channels": info["base_channels"],
        "levels": info["levels"],
        "best_epoch": best_epoch,
        "best_val_pooled_iou_0.5": float(best_iou),
        "seed": int(cfg["train"]["seed"]),
        "val_metrics": sel,
        "note": "weights fitted on TRAIN; threshold selected on VAL by %s; TEST is "
                "evaluated exactly once afterwards (evaluate step)" % crit,
    }
    utils.write_json(tuning_dir / "selected_model.json", selected)
    log.info("selected threshold %.2f on VAL by %s: pooled IoU=%s, macro F1=%s, "
             "MAE=%s m^2, mean_abs_rel_err=%s (tuning took %.1f s)",
             best_thr, crit, sel["val_pooled_iou"], sel["val_macro_f1"], sel["val_mae_m2"],
             sel["val_mean_abs_rel_err"], time.time() - t0)
    return selected


def _plot_curves(path: Path, history: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        log.warning("cannot plot training curves (matplotlib): %s", e)
        return
    epochs = [h["epoch"] for h in history]
    tr = [float(h["train_loss"]) for h in history]
    vl = [float(h["val_loss"]) for h in history]
    vi = [float(h["val_pooled_iou_0.5"]) for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, tr, label="train loss")
    ax1.plot(epochs, vl, label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss (BCE + 1 - Dice)")
    ax1.legend()
    ax2.plot(epochs, vi, marker="o", label="val pooled IoU @ 0.5")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("val pooled IoU")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

"""Train a small area-aware U-Net from the official three inner ZIPs.

The archive supplies the locked split and original architecture. The model,
checkpoint and threshold use train or validation only. Inference writes
per-tile mask and soft-area summaries for the same validation and test IDs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def weighted_share(mask, row_areas):
    return (mask.sum(axis=-1, dtype=np.float32) * row_areas).sum(axis=-1) / (
        mask.shape[-1] * row_areas.sum(axis=-1)
    )


def load_data(root, archive):
    sys.path.insert(0, str(archive / 'p1-unet-fusion'))
    from unet_fusion.io_data import FusionDataset

    raw1, raw2 = (root / f'Problem A Dataset {number}' / 'Dataset' for number in (1, 2))
    ds = FusionDataset({
        'data': dict(optical_source=raw2 / 'pre-disaster optical images.zip',
                     sar_source=raw1 / 'post-disaster SAR images.zip',
                     label_source=raw1 / 'label information.zip',
                     optical_template='before_s2_{id}', sar_template='after_gf3_hh_{id}',
                     label_template='label_{id}', cache_dir=None, ram_cache=False,
                     backend='pil'),
        'georef': dict(label_georef_fallback='use_sar')
    })
    split_path = archive / 'p1-sar-baseline/outputs/run_20261126_180431/split/spatial_split.csv'
    with split_path.open(newline='') as handle:
        split = list(csv.DictReader(handle))
    rows = {name: [r for r in split if r['split'] == name] for name in ('train','val','test')}
    assert [len(x) for x in rows.values()] == [684, 160, 156]
    assert len({r['id'] for r in split}) == 1000
    assert len({(r['block_id'], r['split']) for r in split}) == len({r['block_id'] for r in split})
    data = {}
    for name, rs in rows.items():
        n = len(rs)
        images, labels = np.empty((n, 5, 256, 256), np.uint8), np.empty((n, 256, 256), bool)
        wa, wb = np.empty((n, 256)), np.empty((n, 256))
        for k, r in enumerate(rs):
            i = int(r['id'])
            optical, sar, label = ds.read_optical(i), ds.read_sar(i), ds.read_label(i)
            if any(x is None for x in (optical, sar, label)):
                raise ValueError(f'Tile {i} is missing at least one image or label')
            images[k, :4], images[k, 4], labels[k] = optical, sar, label
            wa[k], wb[k] = ds.row_areas(i, 'sar'), ds.row_areas(i, 'label')
            if not (np.isfinite(wa[k]).all() and np.isfinite(wb[k]).all()):
                raise ValueError(f'Tile {i} has unusable pixel geometry')
        data[name] = (rs, images, labels, wa, wb)
        print(f'Loaded {name}: {n}', flush=True)
    return data


def objectives(logits, labels, wp, true_share, area_weight):
    probs = logits.float().sigmoid()
    dp = (1, 2, 3)
    intersection = (probs * labels).sum(dp)
    dice = (2 * intersection + 1) / (probs.sum(dp) + labels.sum(dp) + 1)
    p_area = (probs.squeeze(1) * wp).sum(dim=(-2, -1))
    area = F.smooth_l1_loss(p_area, true_share, beta=0.025)
    return F.binary_cross_entropy_with_logits(logits.float(), labels) + (1 - dice).mean() + area_weight * area


@torch.no_grad()
def predict(model, image, device, batch_size, amp):
    model.eval()
    probabilities = []
    for start in range(0, len(image), batch_size):
        x = torch.from_numpy(image[start:start+batch_size]).to(device, dtype=torch.float32) / 255
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            probabilities.append(model(x).float().sigmoid().squeeze(1).cpu().numpy())
    return np.concatenate(probabilities)


def grouped_metrics(p, y, wp, wy, cutoff):
    pred = p > cutoff
    area = (pred.sum(axis=-1) * wp).sum(axis=-1) / 1e6
    true = (y.sum(axis=-1) * wy).sum(axis=-1) / 1e6
    tp = int(np.count_nonzero(pred & y))
    union = int(np.count_nonzero(pred | y))
    return tp / union, float(np.mean(np.abs(area - true)))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(data, probabilities, cutoff, out, split):
    from unet_fusion.metrics import boundary_f1

    rs, _, ys, wa, wb = data
    binary = probabilities > cutoff
    rows = []
    for r, p, y, m, a, b in zip(rs, probabilities, ys, binary, wa, wb):
        tp, fp, fn, tn = (int(np.count_nonzero(z)) for z in (m & y, m & ~y, ~m & y, ~m & ~y))
        rows.append(dict(
            **r, tp=tp, fp=fp, fn=fn, tn=tn, one_px_area_m2=a[len(a)//2],
            true_area_m2=float(y.sum(axis=1) @ b), pred_area_m2=float(m.sum(axis=1) @ a),
            soft_area_m2=float(p.sum(axis=1) @ a), true_domain_m2=float(y.shape[1] * b.sum()),
            pred_domain_m2=float(y.shape[1] * a.sum()), boundary_f1=boundary_f1(y, m),
        ))
    write_csv(out / f'q2_area_unet_{split}.csv', rows)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attachments', type=Path, default=project.parent)
    parser.add_argument('--archive', type=Path, default=project.parent.parent / 'APMCM-26-teammate-review')
    parser.add_argument('--out', type=Path, default=project / 'results')
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument('--weights', type=Path, help='Save the selected checkpoint to this path')
    checkpoints.add_argument('--from-checkpoint', type=Path, help='Replay validation and test without fitting')
    parser.add_argument('--epochs', type=int, default=55)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--area-weight', type=float, default=2.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ds = load_data(args.attachments.resolve(), args.archive.resolve())
    from unet_fusion.models import UNetConcat

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = UNetConcat().to(device, memory_format=torch.channels_last)
    if args.from_checkpoint:
        checkpoint = torch.load(args.from_checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'])
        info = checkpoint['config']
        replay_amp = amp and info['bfloat16']
        for split in ('val', 'test'):
            p = predict(model, ds[split][1], device, info['batch_size'], replay_amp)
            evaluate(ds[split], p, info['cutoff'], args.out, split)
        return

    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    _, x, y, a, b = ds['train']
    _, xv, yv, av, bv = ds['val']
    share = weighted_share(y, b).astype(np.float32)
    area_weights = (a / a.sum(axis=1, keepdims=True)).astype(np.float32)
    best, state, best_epoch, history = -1., None, None, []
    print(f'Training on {device} with bfloat16={amp}', flush=True)
    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        losses = []
        for indices in np.array_split(rng.permutation(len(x)), int(np.ceil(len(x) / args.batch_size))):
            xb = torch.from_numpy(x[indices]).to(device, dtype=torch.float32) / 255
            yb = torch.from_numpy(y[indices, None]).to(device, dtype=torch.float32)
            scale = torch.from_numpy(area_weights[indices]).to(device)
            target = torch.from_numpy(share[indices]).to(device)
            # Positional weights follow the image geometry through augmentation.
            scale = scale[:, :, None].expand(-1, -1, 256) / 256
            k = int(rng.integers(4))
            xb, yb, scale = (torch.rot90(t, k, (-2, -1)) for t in (xb, yb, scale))
            if rng.random() < 0.5:
                xb, yb, scale = (torch.flip(t, (-1,)) for t in (xb, yb, scale))
            # Pool the weighted soft area using the original row geometry.
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(xb.contiguous(memory_format=torch.channels_last))
            loss = objectives(logits, yb, scale, target, args.area_weight)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        scheduler.step()
        p = predict(model, xv, device, args.batch_size, amp)
        iou, mae = grouped_metrics(p, yv, av, bv, 0.5)
        history.append(dict(epoch=epoch, loss=float(torch.stack(losses).mean()), val_iou=iou, val_mae_km2=mae))
        if iou > best:
            best, best_epoch = iou, epoch
            state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        print(f'{epoch:02} IoU={iou:.4f} MAE={mae:.4f} s={time.monotonic()-t0:.1f}', flush=True)
    model.load_state_dict(state)
    pval = predict(model, xv, device, args.batch_size, amp)
    tuning = [(float(t), *grouped_metrics(pval, yv, av, bv, t)) for t in np.arange(0.10, 0.901, 0.025)]
    iou_floor = max(row[1] for row in tuning) - 0.005
    cutoff = min((row for row in tuning if row[1] >= iou_floor), key=lambda row: row[2])[0]
    write_csv(args.out / 'q2_area_unet_history.csv', history)
    write_csv(args.out / 'q2_area_unet_tuning.csv', [dict(cutoff=t, iou=i, mae_km2=m) for t,i,m in tuning])
    info = dict(best_epoch=best_epoch, cutoff=cutoff, val_iou_floor=iou_floor, epochs=args.epochs,
                area_loss_weight=args.area_weight, seed=args.seed, batch_size=args.batch_size,
                torch_version=str(torch.__version__), bfloat16=amp)
    (args.out / 'q2_area_unet_config.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    if args.weights:
        args.weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'model': state, 'config': info}, args.weights)
    for split in ('val', 'test'):
        p = pval if split == 'val' else predict(model, ds[split][1], device, args.batch_size, amp)
        evaluate(ds[split], p, cutoff, args.out, split)


if __name__ == '__main__':
    main()

"""Recompute the locked Q1 results from archived per-tile predictions."""
from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT.parent.parent / 'APMCM-26-teammate-review'
SAR = 'p1-sar-baseline/outputs/run_20261126_180431'
CONCAT = 'p1-unet-fusion/outputs/concat/20261126_235633'
DUAL = 'p1-unet-fusion/outputs/dual/20261126_235942'
LANDCOVER = 'p1-landcover-fpfn/outputs/run/20261127_073735'
MODELS = {'SAR threshold': SAR, 'Channel concat': CONCAT, 'Dual encoder': DUAL}
COLORS = ['#527489', '#047f78', '#d37b43', '#7756a2']
STRATA = ['Empty', '0–1%', '1–5%', '5–20%', '>20%']


def split_table(archive):
    rows = pd.read_csv(archive / SAR / 'split/spatial_split.csv').sort_values('id')
    assert rows['id'].is_unique and rows['split'].value_counts().to_dict() == {'train': 684, 'val': 160, 'test': 156}
    assert rows.groupby('block_id')['split'].nunique().eq(1).all()
    return rows


def read_run(archive, run, split, metadata):
    df = pd.read_csv(archive / run / f'eval/{split}/per_patch_metrics.csv').sort_values('id')
    ids = metadata[metadata['split'] == split]
    assert np.array_equal(df['id'], ids['id'])
    df['block_id'] = ids['block_id'].to_numpy()
    assert df[['tp', 'fp', 'fn', 'tn']].sum(axis=1).eq(65536).all()
    return df


def metrics(df, area_col='pred_area_m2'):
    positive, total = df['true_area_m2'], df[area_col]
    e = total - positive
    tp, fp, fn, tn = df[['tp', 'fp', 'fn', 'tn']].sum()
    union = df['tp'] + df['fp'] + df['fn']
    tile_iou = np.divide(df['tp'], union, out=np.ones(len(df)), where=union > 0)
    rel = abs(e) / np.maximum(positive, df['one_px_area_m2'])
    return dict(n=len(df), mae_km2=abs(e).mean()/1e6, bias_km2=e.sum()/1e6,
                estimate_km2=total.sum()/1e6, reference_km2=positive.sum()/1e6,
                wape=abs(e).sum()/positive.sum() if positive.sum() else np.nan,
                pooled_relative_bias=e.sum()/positive.sum() if positive.sum() else np.nan,
                mare=rel.mean(), accuracy=(tp+tn)/(tp+fp+fn+tn),
                iou=tp/(tp+fp+fn) if tp+fp+fn else 1,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1,
                macro_iou=tile_iou.mean(), boundary_f1=df['boundary_f1'].mean())


def exact_block_resamples(df):
    groups = [g.index.to_numpy() for _, g in df.reset_index(drop=True).groupby('block_id')]
    return (np.concatenate([groups[i] for i in draw])
            for draw in product(range(len(groups)), repeat=len(groups)))


def stratum(df):
    pct = 100*(df['tp']+df['fn'])/(df['tp']+df['fp']+df['fn']+df['tn'])
    return pd.cut(pct, [-0.01, 0, 1, 5, 20, 100], labels=STRATA)


def plot_setup():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#e4e9ec',
                         'pdf.fonttype': 42, 'figure.constrained_layout.use': True})


def save(fig, path):
    fig.savefig(path, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def plot_overview(meta, data, figures):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.05))
    for i, (split, g) in enumerate(meta.groupby('split')):
        a.scatter(g['center_lon'], g['center_lat'], s=10, color=COLORS[i], alpha=.85,
                  label=f'{split.capitalize()} ({len(g)})', edgecolors='none')
    a.set(xlabel='Longitude (degrees E)', ylabel='Latitude (degrees N)')
    a.legend(frameon=False, loc='best')
    for i, (label, df) in enumerate(data.items()):
        b.scatter(df['true_area_m2']/1e6, df['pred_area_m2']/1e6, s=10,
                  alpha=.5, color=COLORS[i], label=label, edgecolors='none')
    lim = max(df[['true_area_m2', 'pred_area_m2']].max().max()/1e6 for df in data.values())
    b.axline((0, 0), (1, 1), linestyle='--', color='#494e52', lw=.8)
    b.set(xlabel='Reference area (km²)', ylabel='Predicted area (km²)',
          xlim=(-.1, lim*1.04), ylim=(-.1, lim*1.04))
    b.legend(frameon=False, loc='lower right')
    save(fig, figures / 'q1_split_area.pdf')


def plot_cover(land, figures):
    labels = ['Trees / shrubs / grass', 'Cropland', 'Built-up', 'Bare', 'Water / wetlands']
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 2.7), gridspec_kw={'width_ratios': [1.40, 1]})
    y = np.arange(len(labels))
    a.barh(y, land['a_fp_km2'], color=COLORS[2], label='False positive')
    a.barh(y, -land['a_fn_km2'], color=COLORS[0], label='False negative')
    a.scatter(land['delta_a_km2'], y, s=17, color='#191f25', label='Net error', zorder=4)
    a.axvline(0, color='#444', lw=.7)
    a.set(yticks=y, yticklabels=labels, xlabel='Signed area (km²)')
    a.invert_yaxis()
    a.legend(frameon=False, loc='lower left', fontsize=8)
    b.plot(land['precision'], y, 'o', color=COLORS[2], label='Precision')
    b.plot(land['recall'], y, 's', color=COLORS[0], label='Recall')
    b.set(yticks=y, yticklabels=[], xlabel='Pooled precision / recall', xlim=(.45, 1.0), ylim=a.get_ylim())
    b.legend(frameon=False, loc='lower left', fontsize=8)
    save(fig, figures / 'q1_landcover.pdf')


def audit_landcover(archive, concat):
    classes = ['forest_shrub_grass', 'cropland', 'built_up', 'bare', 'water_wetland']
    land = pd.read_csv(archive / LANDCOVER / 'landcover_summary_test.csv').set_index('class').loc[classes]
    for key in ('tp', 'fp', 'fn', 'tn'):
        assert land[key].sum() == concat[key].sum()
    assert np.allclose(land['a_fp_km2']-land['a_fn_km2'], land['delta_a_km2'], atol=1e-7)
    return land


def recompute(archive, results, figures):
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    meta = split_table(archive)
    data = {key: read_run(archive, path, 'test', meta) for key, path in MODELS.items()}
    blocks, summary, strata = [], [], []
    for model, df in data.items():
        summary.append(dict(model=model, **metrics(df)))
        blocks.extend(dict(model=model, block_id=block, **metrics(group)) for block, group in df.groupby('block_id'))
        strata.extend(dict(model=model, stratum=label, **metrics(group))
                       for label, group in df.groupby(stratum(df), observed=True))
    pd.DataFrame(summary).to_csv(results / 'q1_model_metrics.csv', index=False)
    pd.DataFrame(blocks).to_csv(results / 'q1_block_metrics.csv', index=False)
    pd.DataFrame(strata).to_csv(results / 'q1_strata.csv', index=False)
    land = audit_landcover(archive, data['Channel concat'])
    land[['n_pixels','tp','fp','fn','tn','precision','recall','a_fp_km2','a_fn_km2','delta_a_km2']].to_csv(
        results / 'q1_landcover.csv')
    paired = []
    for indices in exact_block_resamples(data['Channel concat']):
        m = {name: metrics(df.iloc[indices]) for name, df in data.items()}
        paired.append([m['Channel concat']['mae_km2']-m['SAR threshold']['mae_km2'],
                       m['Channel concat']['iou']-m['SAR threshold']['iou']])
    pd.DataFrame(np.quantile(paired, [0.025, 0.5, 0.975], axis=0),
                 columns=['concat_minus_sar_mae_km2','concat_minus_sar_iou'],
                 index=pd.Index([.025, .5, .975], name='quantile')).to_csv(results / 'q1_block_resampling.csv')
    plot_setup()
    plot_overview(meta, data, figures)
    plot_cover(land, figures)
    print(f'Q1 outputs verified on {len(data["Channel concat"])} tiles across '
          f'{data["Channel concat"]["block_id"].nunique()} test blocks.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--out', type=Path, default=PROJECT / 'results')
    parser.add_argument('--figures', type=Path, default=PROJECT / 'figures')
    args = parser.parse_args()
    recompute(args.archive, args.out, args.figures)

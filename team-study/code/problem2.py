"""Audit area-aware fusion and rebuild grade and uncertainty results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from problem1 import (ARCHIVE, COLORS, CONCAT, DUAL, PROJECT, exact_block_resamples,
                      metrics, plot_setup, plt, read_run, save, split_table, stratum)

INTENSITY = 'p2-intensity/outputs/run/20261127_013116'
LEVELS = ['General', 'Relatively strong', 'Strong', 'Extremely strong']
SHORT_LEVELS = ['General', 'Rel. strong', 'Strong', 'Ext. strong']
ABLATIONS = {
    'SAR-only U-Net': 'ablation_sar_only/20261127_003206',
    'Optical-only U-Net': 'ablation_optical_only/20261127_003647',
    'Without optical auxiliary band': 'ablation_no_aux/20261127_003843',
}


def grade(pct, tau):
    return np.searchsorted(tau, pct, side='right')


def read_area_unet(results, split, meta):
    df = pd.read_csv(results / f'q2_area_unet_{split}.csv').sort_values('id')
    indices = meta[meta['split'] == split]
    assert np.array_equal(df['id'], indices['id'])
    assert np.array_equal(df['block_id'], indices['block_id'])
    assert df[['tp', 'fp', 'fn', 'tn']].sum(axis=1).eq(65536).all()
    for kind in ('true', 'pred'):
        assert np.all((df[f'{kind}_area_m2'] >= 0) & (df[f'{kind}_area_m2'] <= df[f'{kind}_domain_m2']))
        df[f'p_{kind}_pct'] = 100*df[f'{kind}_area_m2']/df[f'{kind}_domain_m2']
    return df


def compare_fusion(archive, results, meta, data):
    test = data['test']
    inputs = {'Archive channel concat': read_run(archive, CONCAT, 'test', meta),
              'Archive dual encoder': read_run(archive, DUAL, 'test', meta),
              **{key: read_run(archive, f'p1-unet-fusion/outputs/{path}', 'test', meta)
                 for key, path in ABLATIONS.items()},
              'Area-aware concat': test}
    control = results / 'q2_control'
    if control.exists():
        inputs['Matched zero-area-loss control'] = read_area_unet(control, 'test', meta)
    rows, by_block = [], []
    for label, frame in inputs.items():
        assert np.allclose(frame['true_area_m2'], test['true_area_m2'], rtol=1e-6)
        summary = metrics(frame)
        summary['sparse_mae_km2'] = metrics(frame[stratum(frame) == '0–1%'])['mae_km2']
        rows.append(dict(model=label, **summary))
        by_block.extend(dict(model=label, block_id=block, **metrics(g))
                        for block, g in frame.groupby('block_id'))
    pd.DataFrame(rows).to_csv(results / 'q2_fusion_comparison.csv', index=False)
    pd.DataFrame(by_block).to_csv(results / 'q2_fusion_blocks.csv', index=False)

    summaries = []
    for label in ('Archive channel concat', 'Matched zero-area-loss control'):
        if label not in inputs:
            continue
        baseline = inputs[label]
        paired = []
        for ix in exact_block_resamples(test):
            old, new = metrics(baseline.iloc[ix]), metrics(test.iloc[ix])
            paired.append([new['mae_km2']-old['mae_km2'], new['iou']-old['iou']])
        for q, (mae, iou) in zip([0.025, 0.5, 0.975], np.quantile(paired, [0.025, 0.5, 0.975], axis=0)):
            summaries.append(dict(comparator=label, quantile=q, delta_mae_km2=mae, delta_iou=iou))
    pd.DataFrame(summaries).to_csv(results / 'q2_fusion_block_resampling.csv', index=False)


def grading(archive, results, data):
    archive_info = json.loads((archive / INTENSITY / 'run_info.json').read_text(encoding='utf-8'))
    tau = np.array(archive_info['calibration']['tau_pct'])
    assert np.all(np.diff(tau) > 0) and len(tau) == 3
    val, test = data['val'], data['test']
    abs_resid = abs(val['p_pred_pct'] - val['p_true_pct'])
    q90 = float(abs_resid.quantile(0.9, interpolation='higher'))
    val_q90 = abs_resid.groupby(val['block_id']).quantile(.9, interpolation='higher')
    lower = (test['p_pred_pct'] - q90).clip(0, 100)
    upper = (test['p_pred_pct'] + q90).clip(0, 100)
    old = pd.read_csv(archive / INTENSITY / 'grading_test.csv').sort_values('id')
    assert np.array_equal(old['id'], test['id'])
    truth, fit, previous = (grade(d, tau) for d in (test['p_true_pct'], test['p_pred_pct'], old['p_pred_pct']))
    assert np.array_equal(truth, old['grade_true'])
    assert np.array_equal(previous, old['grade_pred'])
    glo, ghi = grade(lower, tau), grade(upper, tau)
    within = (test['p_true_pct'] >= lower) & (test['p_true_pct'] <= upper)
    per_tile = test[['id','block_id','p_true_pct','p_pred_pct','true_area_m2','pred_area_m2','pred_domain_m2']].copy()
    per_tile['archived_pct'] = old['p_pred_pct'].to_numpy()
    per_tile['grade_true'] = truth
    per_tile['grade_archived'] = previous
    per_tile['grade_pred'] = fit
    per_tile['interval_low_pct'], per_tile['interval_high_pct'] = lower, upper
    per_tile['grade_low'], per_tile['grade_high'] = glo, ghi
    per_tile['percentage_covered'] = within
    per_tile.to_csv(results / 'q2_grades.csv', index=False)
    transitions = np.zeros((4, 4), dtype=int)
    np.add.at(transitions, (truth, fit), 1)
    pd.DataFrame(transitions, index=pd.Index(LEVELS, name='reference'), columns=LEVELS).to_csv(
        results / 'q2_grade_transitions.csv')

    changes = []
    configs = [('+{0:g} pp', n) if n > 0 else ('{0:g} pp', n) for n in (-10, -5, 5, 10)]
    for pattern, delta in configs:
        updated = grade(np.clip(test['p_pred_pct'] + delta, 0, 100), tau)
        changes.append(dict(perturbation=pattern.format(delta), changed_vs_original=int((updated != fit).sum()),
                            different_from_reference=int((updated != truth).sum())))
    for factor in (0.8, 1.2):
        updated = grade(np.clip(factor * test['p_pred_pct'], 0, 100), tau)
        changes.append(dict(perturbation=f'Area × {factor}', changed_vs_original=int((updated != fit).sum()),
                            different_from_reference=int((updated != truth).sum())))
    pd.DataFrame(changes).to_csv(results / 'q2_grade_sensitivity.csv', index=False)
    info = dict(thresholds_pct=tau.tolist(), calibration_tiles=844,
                archived_grade_errors=int((previous != truth).sum()), area_unet_grade_errors=int((fit != truth).sum()),
                area_unet_grade_errors_by_two_or_more=int((np.abs(fit-truth) >= 2).sum()),
                validation_absolute_residual_q90_pp=q90,
                validation_q90_by_block_pp={str(key): val for key, val in val_q90.items()},
                test_coverage_tiles=int(within.sum()), test_interval_single_grade_tiles=int((glo == ghi).sum()),
                test_interval_grade_coverage_tiles=int(((glo <= truth) & (truth <= ghi)).sum()), test_tiles=len(test))
    (results / 'q2_grade_summary.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf-8')
    return per_tile, q90, transitions, tau


def plot_grades(figures, grades, radius, trans, tau):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.9, 3.2), gridspec_kw={'width_ratios': [1, 1.28]})
    ax.imshow(trans, cmap='Blues', vmin=0, vmax=trans.max())
    ax.grid(False)
    for i, j in np.ndindex(trans.shape):
        ax.text(j, i, f'{trans[i, j]}', va='center', ha='center', color='white' if trans[i,j] > 0.55*trans.max() else '#242b30')
    ax.set(xticks=range(4), xticklabels=SHORT_LEVELS, yticks=range(4), yticklabels=SHORT_LEVELS,
           xlabel='Predicted intensity', ylabel='Reference intensity')
    plt.setp(ax.get_xticklabels(), rotation=25, ha='right', rotation_mode='anchor')
    residual = grades['p_pred_pct'] - grades['p_true_pct']
    bx.axhspan(-radius, radius, color='#047f7817', label='Validation residual envelope')
    bx.axhline(0, color='#555', lw=.75)
    for threshold in tau:
        bx.axvline(threshold, linestyle=':', color='#737d85', lw=.9)
    agree = grades['grade_true'] == grades['grade_pred']
    for mask, col, label in ((agree, COLORS[0], 'Grade agrees'), (~agree, COLORS[2], 'Grade changes')):
        bx.scatter(grades.loc[mask, 'p_true_pct'], residual[mask], s=18,
                   c=col, alpha=.67, edgecolors='none', label=label)
    bx.set(xlabel='Reference inundation (%)', ylabel='Predicted minus reference (pp)')
    bx.legend(frameon=False, loc='best', fontsize=8)
    save(fig, figures / 'q2_grades.pdf')


def plot_training(results, figures):
    histories = {'Area-aware concat': pd.read_csv(results / 'q2_area_unet_history.csv')}
    if (results / 'q2_control').exists():
        histories['Zero area loss'] = pd.read_csv(results / 'q2_control/q2_area_unet_history.csv')
    tuning = pd.read_csv(results / 'q2_area_unet_tuning.csv')
    config = json.loads((results / 'q2_area_unet_config.json').read_text(encoding='utf-8'))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.9, 2.64))
    for i, (legend, history) in enumerate(histories.items()):
        ax.plot(history['epoch'], history['val_iou'], color=COLORS[i+1], label=legend, alpha=.87)
    ax.axvline(config['best_epoch'], linestyle=':', color='#737d85')
    ax.set(xlabel='Epoch', ylabel='Validation pooled IoU at 0.5')
    ax.legend(frameon=False, fontsize=8)
    good = tuning['iou'] >= config['val_iou_floor']
    bx.plot(tuning['cutoff'], tuning['mae_km2'], color=COLORS[0], label='Candidate cutoff')
    bx.scatter(tuning.loc[good,'cutoff'], tuning.loc[good,'mae_km2'], color=COLORS[1],
               s=14, label='Meets overlap floor', zorder=3)
    bx.axvline(config['cutoff'], linestyle=':', color='#737d85')
    bx.set(xlabel='Probability cutoff', ylabel='Validation area MAE (km²)')
    bx.legend(frameon=False, fontsize=8)
    save(fig, figures / 'q2_validation.pdf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--out', type=Path, default=PROJECT / 'results')
    parser.add_argument('--figures', type=Path, default=PROJECT / 'figures')
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    meta = split_table(args.archive)
    data = {split: read_area_unet(args.out, split, meta) for split in ('val', 'test')}
    compare_fusion(args.archive, args.out, meta, data)
    grades, radius, trans, tau = grading(args.archive, args.out, data)
    plot_setup()
    plot_grades(args.figures, grades, radius, trans, tau)
    plot_training(args.out, args.figures)
    print(f'Q2 grading and sensitivity verified on {len(grades)} tiles.')


if __name__ == '__main__':
    main()

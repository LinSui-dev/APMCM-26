"""p2-intensity: four-level flood inundation intensity classification (P2).

Based on the newly-inundated area A_new and its proportion of the patch's
total area p = A_new / A_study, each Attachment-1 patch (one 256x256 image =
one study patch) is graded into four levels: general / relatively strong /
strong / extremely strong (一般 / 较强 / 强 / 极强).

Discipline:
  * thresholds are calibrated ONLY on train+val TRUTH p (label georef); the
    TEST set never participates in threshold selection;
  * default rule: quantiles q=[0.50, 0.75, 0.90] of train+val truth p
    (np.quantile method 'linear' - written down and reproducible); optional
    rules: user-specified tau, or a 2-D rule (p primary + A_new lower bound);
  * there are NO official thresholds in the problem statement - the calibrated
    thresholds are OUR operational definition for THIS spatial unit (one
    patch). They must NOT be reused for P3 counties or 1 km grids without
    re-calibration;
  * error/uncertainty propagation: transition matrix truth-vs-predicted
    grades, sensitivity to p shifts of +/-5/+/-10 percentage points (clamped
    to [0,100]) and to A_new scalings of +/-20%, plus a list of "critical"
    units within +/-5 pp of the nearest threshold;
  * the test set uses the EXPORTED concat-model masks only: no inference, no
    threshold re-selection. The locked official P1 numbers are quoted, never
    recomputed here.
"""
__version__ = "0.1.0"

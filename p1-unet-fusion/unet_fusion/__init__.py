"""p1-unet-fusion: two small U-Net variants for 2026 APMCM Problem A, Problem 1.

Model A "concat":   pre-disaster optical (4 ch) + post-disaster SAR (1 ch) are
                    stacked into one 5-channel image fed to a single small U-Net.
Model B "dual":     optical and SAR each get their own encoder; the two
                    bottlenecks are fused and a single decoder follows.

The dataset split is NEVER re-created here: the spatial split produced by the
SAR baseline (`spatial_split.csv`, 684 train / 160 val / 156 test) is loaded
and hard-checked. Metrics keep the exact same definitions as the SAR baseline
(`sar_baseline/metrics.py`), with `mean_abs_rel_err` added as the formal
relative area error.
"""

__version__ = "0.1.0"

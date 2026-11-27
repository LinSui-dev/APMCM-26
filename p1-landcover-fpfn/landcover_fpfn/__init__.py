"""p1-landcover-fpfn: land-cover stratified FP/FN analysis for Problem A, P1.

Task of P1: "Analyze how false positives and false negatives under different
land-cover conditions affect the estimation of newly inundated area."

This package is POST-PROCESSING ONLY:
  * it reads the label TIFs and the concat-U-Net exported prediction masks
    (pred_{id}.npy, 256x256 uint8 0/1);
  * it samples the ESA WorldCover 10 m product (a land-cover PROXY, never
    ground truth, never used for training) onto each patch's own grid, or -
    in smoke runs only, when WorldCover is absent - falls back to a fixed-seed
    KMeans clustering of the pre-disaster optical RGB (explicitly marked as an
    optical clustering proxy, NOT an official land-cover stratification);
  * it stratifies TP/FP/FN/TN per merged land-cover class and accumulates the
    area contributions A(FP_s), A(FN_s), DeltaA_s = A(FP_s) - A(FN_s) using
    each patch's OWN georeferencing (per-row pixel areas, ~75 m2 at ~29N -
    computed per file, never a hard-coded constant);
  * it never re-trains, never re-runs inference, never re-selects the binarization
    threshold, never re-creates or re-checks-as-official the locked P1 numbers.

The existing p1-unet-fusion package (unet_fusion/georef.py, io_data.py,
split_io.py, utils.py) is reused READ-ONLY via sys.path; no file there is
modified. The spatial split CSV (684 train / 160 val / 156 test) is loaded and
hard-checked in full mode - it is never re-created.
"""

__version__ = "0.1.0"

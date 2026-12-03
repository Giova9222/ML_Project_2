# Vendored CASCADE (`cascade2p`)

Source: https://github.com/HelmchenLabSoftware/Cascade, `cascade2p/` at commit
`5c5ccef3e45e1bf8b9bf0ae62a23a0f5d1550299`. Authors: Peter Rupprecht, Adrian Hoffmann
et al. GNU GPL v3 (see `LICENSE`).

This is the baseline. The files are the upstream files, so the CNN, the ground-truth
noise calibration, the dataset balancing, the training schedule and the
prediction/thresholding are exactly Helmchen lab's code.

The only edits are three import/alias fixes for NumPy 2 and SciPy ≥ 1.14. Each one is
marked `# [compat]` and none changes numerics:

```diff
utils.py:48
- from scipy.ndimage.filters import gaussian_filter
+ from scipy.ndimage import gaussian_filter
utils.py:405   (error path: a dataset contributes no data at this noise level)
-            dataset_sizes[dataset_index] = np.NaN
+            dataset_sizes[dataset_index] = np.nan
cascade.py:690-691
-        from scipy.ndimage.filters import gaussian_filter
-        from scipy.ndimage.morphology import binary_dilation
+        from scipy.ndimage import gaussian_filter
+        from scipy.ndimage import binary_dilation
```

Tested unmodified otherwise with TensorFlow 2.21 / Keras 3.15, NumPy 2.5, SciPy 1.18.
Do not edit these files. Put project code in the top-level modules.

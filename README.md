# Spike inference from calcium imaging: window transformer vs CASCADE

CS-433 (EPFL) Machine Learning, Project 2. Marco Valerio Marmo, Isaia Mossi, Giovanni Nostro.

A small transformer reads 16 frames (2.1 s) of ΔF/F around frame *t* and predicts the spike rate at *t*.
It is compared with [CASCADE](https://github.com/HelmchenLabSoftware/Cascade) (Rupprecht et al., 2021) under
identical conditions: both use CASCADE's own preprocessing (7.5 Hz, noise levels 2–7, Gaussian-smoothed
target, σ = 0.2 s), and CASCADE is retrained from scratch on exactly the same training neurons in every fold.
Two further baselines fit ridge regression on the raw 16-frame windows and on frozen MOMENT embeddings.

## Results (4-fold cross-validation, 233 GCaMP6/GCaMP8 test neurons)

Correlation per neuron, mean ± std over folds; MSE: median over folds.

| Model | All | GCaMP6 | GCaMP8 | MSE |
|---|---|---|---|---|
| Ridge (raw windows) | 0.7634 ± 0.0159 | 0.7507 ± 0.0254 | 0.7754 ± 0.0186 | 0.0975 |
| CASCADE | 0.8366 ± 0.0062 | 0.8497 ± 0.0149 | 0.8229 ± 0.0227 | 0.0624 |
| MOMENT (frozen) + ridge | 0.7903 ± 0.0063 | 0.7734 ± 0.0142 | 0.8069 ± 0.0105 | 0.0571 |
| Transformer | **0.8456 ± 0.0044** | 0.8523 ± 0.0143 | 0.8383 ± 0.0177 | 0.0572 |

Paired difference transformer − CASCADE: +0.0089 ± 0.0031 (positive in all 4 folds). The transformer's training pool
is capped like CASCADE's, at 5M windows per noise level. Full tables in `results/summary/`.

## Setup

Python 3.9 (the version of the Kuma cluster, where every run was made); `requirements.txt` pins the versions used.

```bash
pip install -r requirements.txt        # see the file for the extra MOMENT step
```

TensorFlow (CASCADE) and PyTorch crash when loaded into one process, so `models/baseline_model.py` always runs
CASCADE in a subprocess.

## Data

The ground truth comes from the CASCADE repository (`Ground_truth/`, one folder per dataset, one `.mat` file
per neuron). Download all of it into `data/raw/<dataset>/`:

```bash
python src/cascade_data/cli.py download --limit 1000000     # all files of all datasets
python src/cascade_data/cli.py list                         # available datasets
python src/cascade_data/cli.py download --limit 1000000 --dry-run
```

Downloads are idempotent. The 25 datasets DS02–DS21 and DS28–DS32 are used.

## Final Transformer ensemble

From the repository root on Kuma, with the ground truth in `data/raw/` and the
environment in `~/venvs/ml2`, run:

```bash
mkdir -p logs
sbatch slurm/final.sbatch
```

This fits five members using all 25 datasets without holding out neurons.
Each member runs for 6,300 bootstrap updates (the median best validation step
across the 20 CV members), with 5M windows per noise level at most.
The final EMA weights and configuration are saved together in
`results/models/transformer/final_model.pt`. Copy this file to the same path
on the inference machine. The CV and LODO checkpoints are separate.

With the checkpoint in place, inference runs on CUDA or CPU without ground truth:

```python
from models.final_model import predict

rates = predict(dff, frame_rate=30)
```

```bash
python models/final_model.py --input traces.npy --frame_rate 30 --output spikes.npy
```

Pass finite fractional ΔF/F values shaped (frames,) or (neurons, frames).
The output has the same shape and contains smoothed spikes/s (σ = 0.2 s).
Traces are linearly interpolated to 7.5 Hz (at least 16 frames required).
The ensemble mean in spikes/frame is multiplied by 7.5 and interpolated back
to the input times, holding the last value beyond the final model sample.
The effective resolution remains 7.5 Hz. Windows use zero padding near the
edges, so boundary predictions are less reliable.

If the checkpoint is missing, both the CLI and Python API train first
(requires CUDA and ground truth). Without input the CLI only ensures a model
exists. Use `--retrain` or `predict(..., retrain=True)` to refit explicitly.

## Reproducing the results

All training runs on a GPU (we used one L40S per job on EPFL's Kuma cluster, under 4 h per fold).

Every random step is seeded (split, training windows, transformer members, CASCADE retraining, MOMENT training
traces), with deterministic cuDNN / TensorFlow kernels, so the same command trains the same models on the same
hardware. The trained models of the reported run are included (see step 1). The reported runs were made before the
CASCADE and MOMENT seeds and the deterministic kernels were added, so retraining gives very close but not
bit-identical numbers; the split and the training windows are the same.

**1. Transformer and CASCADE, one job per fold** (`k` = 0..3):

```bash
sbatch slurm/window.sbatch --fold k --split_seed 0 --max_windows 5000000     # or: python models/window_transformer.py ...
```

For fold *k* this:
- builds the split by neuron: the GCaMP6 V1 (DS09–16) and GCaMP8 (DS30–32) neurons are shuffled once
  (seed 0) and cut into four quarters; quarter *k* is the test set, 10% of the remaining neurons of DS11,
  DS13, DS30 and DS31 are validation, and everything else (all 25 datasets) is training. The split is
  deterministic; the reference lists are in `results/splits/`. The per-split links go to `work/`
  (rebuilt when missing);
- builds the training windows with CASCADE's preprocessing and keeps a random 5M per noise level, CASCADE's
  default cap (`--max_windows`; without it all ~12M per level are kept). Cached in `work/` (a few GB per fold);
- trains 5 bootstrap members of the transformer (`results/models/transformer/`), then trains CASCADE on the same
  neurons (`results/models/cascade/cascade_fold<k>_seed0/`; skipped if that model already exists);
- scores both on the test neurons and saves the predictions to
  `results/predictions/fold<k>_seed0_bag5_cap5M_w16_seed0_d64_l3.npz`.

`--no_train` reloads the saved members instead of training. The trained models of the reported run are in the
repository (`results/models/transformer/fold<k>_seed0_bag5_cap5M_w16_seed0_d64_l3_m<0-4>.pt`, 0.7 MB each, and
`results/models/cascade/cascade_fold<k>_seed0/`, 9 MB each), so
`python models/window_transformer.py --fold k --split_seed 0 --max_windows 5000000 --no_train` predicts the test
set of fold *k* with both models without training (GPU needed). Each fold's models were trained without its test
neurons, so they are only valid on that fold.

**Leave one dataset out**, one job per held-out dataset (`DSxx` = DS09–DS16, DS30–DS32):

```bash
sbatch slurm/window.sbatch --lodo DSxx --max_windows 5000000
```

All neurons of the held-out dataset are the test set, and both models are trained on the other 24 datasets
(validation neurons as in the folds). Predictions: `results/predictions/lodo_DSxx_seed0_bag5_cap5M_w16_seed0_d64_l3.npz`;
trained models: `results/models/transformer/lodo_DSxx_seed0_bag5_cap5M_w16_seed0_d64_l3_m<0-4>.pt` and
`results/models/cascade/cascade_lodo_DSxx_seed0/` (`--lodo DSxx --max_windows 5000000 --no_train` reuses them).

**Uncapped training pool** (all ~12M windows per noise level instead of 5M), one job per fold:

```bash
sbatch slurm/window.sbatch --fold k --split_seed 0 --max_windows 0
```

Predictions: `results/predictions/fold<k>_seed0_bag5_w16_seed0_d64_l3.npz`. CASCADE is not retrained here: the
model of the capped run of the same fold is reused (it has the same name). These runs are not in the report; they show the effect of the cap.

**2. MOMENT baseline** (after step 1 for the same fold, which builds `work/`):

```bash
sbatch slurm/moment.sbatch --fold k --split_seed 0
```

It needs `momentfm`, installed separately (see `requirements.txt`); the pretrained weights (`AutonLab/MOMENT-1-base`)
are downloaded from Hugging Face on the first run. Predictions: `results/predictions/moment_linear_base_fold<k>_seed0.npz`.

**Raw-window ridge baseline** (CPU, independent of steps 1 and 2):

```bash
python models/ridge_raw.py
```

Uses the four neuron partitions in `results/splits/` and the same CASCADE preprocessing
as the capped transformer (seed 0, up to 5M windows per noise level). The only inputs
are 16 raw fluorescence samples, standardized using training statistics per position.
Ridge minimizes mean squared error plus lambda times the squared weight norm, with
an unpenalized intercept. Select lambda among powers of ten from 1e-6 through 1 by
validation correlation per neuron after clipping predictions at zero. Test trials
are trimmed by 32 frames on each side, as for the transformer.

Each `results/predictions/ridge_raw_fold<k>_seed0.npz` stores predictions, targets,
neuron IDs, validation scores and coefficients in raw input units. Use `--fold k`
for a single fold or `--summary` to rebuild `results/summary/ridge_raw.csv` from all
four files. The CV row reports mean correlations and median MSE across folds.

**3. Tables and figures:**

All tables and figures come from the `analysis/` folder, one function per analysis, from the saved predictions (no GPU).
`results.ipynb` shows them all: by default it only reads `results/summary/` and `report/figures/`; with
`REGENERATE = True` (first cell) it rebuilds them first. From the terminal:

```bash
python -m analysis.main            # every table and figure of the report (CV, noise levels, spike counts, leave one dataset out)
```

It needs `results/predictions/` (including the `lodo_*.npz` runs of `models/window_transformer.py --lodo DSxx`) and
`data/raw/`.

Run `python -m analysis.sanity` to check the effect of excluding DS09 and broken trials,
count GCaMP8 neurons above noise level 7 and compare the paired tests by neuron and by dataset.
This only needs the saved predictions and writes `results/summary/sanity_checks.csv`.

## Files

| File | Role |
|---|---|
| `models/window_transformer.py` | split, training data, transformer, CASCADE retraining, scoring, predictions |
| `common.py` | constants (frame rate, window, trimming, indicators) and helpers shared by the scripts |
| `models/baseline_model.py` | CASCADE wrapper (train / predict in a subprocess) |
| `cascade2p/` | CASCADE, copied from the [official repository](https://github.com/HelmchenLabSoftware/Cascade) (license in `cascade2p/LICENSE`) |
| `models/ridge_raw.py` | ridge regression on raw 16-frame windows, validation and 4-fold scores |
| `models/moment_frame_probe.py` | frozen MOMENT-1-base embeddings + ridge regression |
| `analysis/` | every table and figure of the report from the saved predictions, `cross_validation.py` (CV tables, Figures 1-2, noise levels), `spikes.py` (spike counts and their calibration), `held_out.py` (leave one dataset out), `utils.py` (shared helpers), `main.py` (all of them) |
| `results.ipynb` | all tables and figures of the report in one notebook |
| `src/cascade_data/` | ground-truth download and indexing |
| `slurm/` | job scripts for the Kuma cluster |
| `results/models/` | trained transformer members and CASCADE models of the reported runs, one set per fold and per held-out dataset |
| `results/predictions/` | test-set predictions of every model and fold (compressed `.npz`), the input of `analysis/` |
| `results/splits/` | the four fold splits (train / val / test neuron lists) |
| `results/summary/` | CV tables (overall, per indicator, per dataset, per noise range) |
| `report/` | LaTeX source of the report (IEEE template), its figures |

## External code, models and data

- **CASCADE** (Rupprecht et al., *Nature Neuroscience* 24, 2021): baseline and preprocessing. The code in `cascade2p/`
  is copied from the [official repository](https://github.com/HelmchenLabSoftware/Cascade) (license in
  `cascade2p/LICENSE`).
- **CASCADE ground-truth database** (same paper): all training and test data, downloaded by `src/cascade_data/`.
- **MOMENT-1-base** (Goswami et al., ICML 2024): frozen foundation model, through the
  [`momentfm`](https://github.com/moment-timeseries-foundation-model/moment) package and the
  [`AutonLab/MOMENT-1-base`](https://huggingface.co/AutonLab/MOMENT-1-base) weights.
- **Libraries**: PyTorch (transformer, MOMENT), TensorFlow / Keras (CASCADE), NumPy, SciPy, h5py, matplotlib,
  pandas, Jupyter, PyYAML and ruamel.yaml; see `requirements.txt`.

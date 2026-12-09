# Spike inference from calcium imaging: window transformer vs CASCADE

CS-433 (EPFL) Machine Learning, Project 2. Marco Valerio Marmo, Isaia Mossi, Giovanni Nostro.

A small transformer reads 16 frames (2.1 s) of ΔF/F around frame *t* and predicts the spike rate at *t*.
It is compared with [CASCADE](https://github.com/HelmchenLabSoftware/Cascade) (Rupprecht et al., 2021) under
identical conditions: both use CASCADE's own preprocessing (7.5 Hz, noise levels 2–7, Gaussian-smoothed
target, σ = 0.2 s), and CASCADE is retrained from scratch on exactly the same training neurons in every fold.
A frozen time-series foundation model (MOMENT) with a ridge read-out is a third baseline.

## Results (4-fold cross-validation, 233 GCaMP6/GCaMP8 test neurons)

Correlation per neuron, mean ± std over folds; MSE: median over folds.

| Model | All | GCaMP6 | GCaMP8 | MSE |
|---|---|---|---|---|
| CASCADE | 0.8367 ± 0.0062 | 0.8497 ± 0.0149 | 0.8229 ± 0.0227 | 0.0624 |
| MOMENT (frozen) + ridge | 0.7903 ± 0.0063 | 0.7734 ± 0.0142 | 0.8069 ± 0.0105 | 0.0571 |
| Transformer | **0.8456 ± 0.0044** | 0.8523 ± 0.0143 | 0.8383 ± 0.0177 | 0.0572 |

Paired difference transformer − CASCADE: +0.0089 ± 0.0031 (positive in all 4 folds). The transformer's training pool
is capped like CASCADE's, at 5M windows per noise level; without the cap it reaches 0.8443 ± 0.0054. Full tables in
`results/summary/` (uncapped run: `results/summary/full_pool/`).

## Setup

```bash
pip install -r requirements.txt        # see the file for the extra MOMENT step
```

TensorFlow (CASCADE) and PyTorch crash when loaded into one process, so `baseline_model.py` always runs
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

## Reproducing the results

All training runs on a GPU (we used one L40S per job on EPFL's Kuma cluster, under 4 h per fold).

**1. Transformer and CASCADE, one job per fold** (`k` = 0..3):

```bash
sbatch slurm/window.sbatch --fold k --split_seed 0 --max_windows 5000000     # or: python window_transformer.py ...
```

For fold *k* this:
- builds the split by neuron: the GCaMP6 V1 (DS09–16) and GCaMP8 (DS30–32) neurons are shuffled once
  (seed 0) and cut into four quarters; quarter *k* is the test set, 10% of the remaining neurons of DS11,
  DS13, DS30 and DS31 are validation, and everything else (all 25 datasets) is training. The split is
  deterministic; the reference lists are in `results/splits/`. The per-split links go to `work/`
  (rebuilt when missing);
- builds the training windows with CASCADE's preprocessing and keeps a random 5M per noise level, CASCADE's
  default cap (`--max_windows`; without it all ~12M per level are kept). Cached in `work/` (a few GB per fold);
- trains 5 bootstrap members of the transformer (`window_models/`), then trains CASCADE on the same
  neurons (`results/dataset_run/models/cascade_fold<k>_seed0/`; skipped if that model already exists);
- scores both on the test neurons and saves the predictions to
  `results/predictions/fold<k>_seed0_bag5_cap5M_w16_seed0_d64_l3.npz`.

`--no_train` reloads the saved members instead of training.

**2. MOMENT baseline** (after step 1 for the same fold, which builds `work/`):

```bash
sbatch slurm/moment.sbatch --fold k --split_seed 0
```

**3. Tables and figures:**

```bash
python make_tables.py              # results/predictions/ -> the CV tables in results/summary/ (no GPU)
python report/make_fig_results.py  # Figure 1, from results/summary/
python fig2_traces.py --fold 1 --trial 106 --out report/figures/example_trace.pdf   # Figure 2 (whole trial)
python fig2_traces.py              # every test trial of every fold -> figures_fig2/
```

`fig2_traces.py` needs only `results/predictions/` and `data/raw/` (no GPU).

## Files

| File | Role |
|---|---|
| `window_transformer.py` | split, training data, transformer, CASCADE retraining, scoring, predictions |
| `baseline_model.py` | CASCADE wrapper (train / predict in a subprocess) |
| `cascade2p/` | CASCADE, vendored unmodified apart from NumPy 2 / SciPy fixes and a data cap (`cascade2p/VENDORED.md`) |
| `moment_frame_probe.py` | frozen MOMENT-1-base embeddings + ridge regression |
| `make_tables.py` | CV tables (overall, per indicator, per fold and dataset) from the saved predictions |
| `collect_results.py` | score tables parsed from the Slurm logs (`all_runs.csv`) |
| `fig2_traces.py` | Figure 2: ΔF/F, true spikes, CASCADE and transformer rates over one whole test trial |
| `src/cascade_data/` | ground-truth download and indexing |
| `slurm/` | job scripts for the Kuma cluster |
| `results/splits/` | the four fold splits (train / val / test neuron lists) |
| `results/summary/` | CV tables (overall, per indicator, per dataset, per noise range) |
| `report/` | LaTeX source of the report (IEEE template), its figures and `make_fig_results.py` |

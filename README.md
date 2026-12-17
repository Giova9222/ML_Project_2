# Spike inference from calcium imaging with a noise-conditioned window transformer

CS-433 Machine Learning (EPFL), Project 2. Marco Valerio Marmo, Isaia Mossi, Giovanni Nostro.
Hosted by the Priestley group (EPFL).

A small transformer reads 16 frames (2.1 s) of ΔF/F around frame *t*, plus the noise level of the trace as an
extra token, and predicts the spike rate at *t*. It is compared with
[CASCADE](https://github.com/HelmchenLabSoftware/Cascade) (Rupprecht et al., 2021) under identical conditions:
both use CASCADE's preprocessing (7.5 Hz, noise levels 2–7, target smoothed with σ = 0.2 s, at most 5M windows
per noise level), and CASCADE is retrained from scratch on the same training neurons in every fold. A ridge
regression on the same 16-frame windows is the linear baseline.

## Results

4-fold cross-validation by neuron, 233 GCaMP6/GCaMP8 test neurons. Pearson correlation per neuron, mean ± std
over folds; MSE: mean over folds. Three broken trials (noise level above 50) are excluded from all metrics.

| Model | All | GCaMP6 | GCaMP8 | MSE |
|---|---|---|---|---|
| Ridge | 0.7653 ± 0.0147 | 0.7507 ± 0.0254 | 0.7793 ± 0.0118 | 0.0865 |
| CASCADE | 0.8381 ± 0.0069 | 0.8497 ± 0.0149 | 0.8258 ± 0.0202 | 0.0569 |
| Transformer | **0.8466 ± 0.0054** | **0.8523 ± 0.0143** | **0.8403 ± 0.0159** | **0.0505** |

The transformer's correlation is higher than CASCADE's by:
- **+0.0084 ± 0.0028** in cross-validation, in all 4 folds;
- **+0.0137** when the test dataset is left out of training entirely (11 runs, one per dataset), and
  higher on 146 of the 233 neurons;
- **+0.037** on recordings with noise level 7–11.3, noisier than CASCADE's training data (levels 2–7).

Fixing the noise token to a constant lowers the transformer's correlation by 0.0116 (0.030 on noise above 7),
in all 4 folds (appendix, `results/noise_ablation/summary.csv`).

All tables are in `results/summary/`, all figures in `report/figures/`.

## Repository

```
.
├── models/
│   ├── window_transformer.py   split, training windows, transformer, CASCADE retraining, scoring (CV and LODO)
│   ├── baseline_model.py       CASCADE wrapper (runs in a subprocess)
│   ├── ridge_raw.py            ridge baseline on raw 16-frame windows (CPU)
│   ├── noise_ablation.py       appendix: same training with a constant noise token
│   └── final_model.py          final ensemble trained on all data, and predict() for new recordings
├── analysis/                   every table and figure of the report, from the saved predictions (CPU)
│   ├── main.py                 runs all of them
│   ├── cross_validation.py     CV tables, gain per indicator, example trace, noise levels
│   ├── spikes.py               spike counts and their calibration
│   ├── held_out.py             leave one dataset out
│   └── sanity.py               sanity checks (DS09, broken trials, high-noise neurons)
├── results/
│   ├── splits/                 the four fold splits (train / val / test neurons)
│   ├── models/                 trained transformer and CASCADE models of every reported run, final ensemble
│   ├── noise_ablation/         ablation weights, test predictions per fold, summary.csv
│   ├── predictions/            test-set predictions of every model, fold and held-out dataset (.npz)
│   └── summary/                CSV tables
├── cascade2p/                  CASCADE, copied unmodified from the official repository
├── src/cascade_data/           ground-truth download helper, provided by the hosting lab (not our code)
├── report/                     LaTeX source and figures of the report
├── common.py                   constants and helpers shared by models/ and analysis/
├── results.ipynb               all tables and figures in one notebook
└── requirements.txt
```

## Setup

Python 3.9 (the version all runs were made with). `requirements.txt` pins the versions we used.

```bash
python3.9 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Use the pinned TensorFlow / Keras versions: with other versions, CASCADE's saved models gave different
predictions in our tests. TensorFlow and PyTorch crash when loaded in the same process, so CASCADE always runs in
a subprocess (`models/baseline_model.py`).

### Data

The ground truth is the CASCADE database (25 datasets, DS02–DS21 and DS28–DS32, one `.mat` file per neuron),
taken from the `Ground_truth/` folder of the [CASCADE repository](https://github.com/HelmchenLabSoftware/Cascade)
(master branch, downloaded December 2026). Download it into `data/raw/<dataset>/`:

```bash
python src/cascade_data/cli.py download --limit 1000000
```

The download also fetches DS01 and DS22–DS27; they are not used. Downloads can be resumed. They are pinned to
CASCADE commit `5c5ccef`, whose files match ours, and `window_transformer.py` stops if a rebuilt fold differs
from `results/splits/`.
`python src/cascade_data/cli.py list` lists the datasets.

## Reproducing the report (no GPU)

All tables and figures are computed from the saved predictions in `results/predictions/`:

```bash
python -m analysis.main
```

This writes `results/summary/*.csv` and `report/figures/*` in a few minutes. The spike-count analyses also read
`data/raw/`. `results.ipynb` shows every table and figure; it reads the saved outputs, or rebuilds them first
with `REGENERATE = True` in its first cell.

The sanity checks alone: `python -m analysis.sanity`.

## Using the trained model

`results/models/transformer/final_model.pt` holds 5 members trained on all 25 datasets (6,300 steps each, the
median best step of the 20 CV members). Inference needs only ΔF/F traces and their frame rate, and runs on CPU or GPU:

```python
from models.final_model import predict
rates = predict(dff, frame_rate=30)      # dff: (frames,) or (neurons, frames), fractional ΔF/F
```

```bash
python models/final_model.py --input traces.npy --frame_rate 30 --output spikes.npy
```

Traces are resampled to 7.5 Hz (at least 16 frames), and the output is the smoothed rate in spikes/s on the
input time grid. Predictions near the start and end of a trace are less reliable (zero padding). Without
`final_model.pt`, or with `--retrain`, the ensemble is trained first (needs a CUDA GPU and `data/raw/`).

The report's numbers come from the per-fold and per-dataset models below, not from this ensemble.

## Retraining

Training needs a CUDA GPU. We used one NVIDIA L40S per job on EPFL's Kuma cluster: per fold, about 10–15 min for
the transformer and 43 min for CASCADE, plus the preprocessing. Run all commands from the repository root.

**Cross-validation**, one run per fold (`k` = 0..3):

```bash
python models/window_transformer.py --fold k --split_seed 0 --max_windows 5000000
```

This builds the split of fold *k* (identical to `results/splits/`), the training windows (cached in `work/`, a
few GB), trains the 5 transformer members, retrains CASCADE on the same neurons (skipped if its model already
exists), and saves the test predictions to `results/predictions/fold<k>_seed0_bag5_cap5M_w16_seed0_d64_l3.npz`.
Add `--no_train` to predict with the saved models instead of training.

**Leave one dataset out**, one run per held-out dataset (DS09–DS16, DS30–DS32):

```bash
python models/window_transformer.py --lodo DS30 --max_windows 5000000
```

**Ridge baseline** (CPU, all four folds, then `results/summary/ridge_raw.csv`):

```bash
python models/ridge_raw.py
```

**Noise-token ablation** (appendix): the same 4-fold runs, with the noise token fixed at 4.5 (the middle of
levels 2–7) for every window. One run per fold, then the comparison with the full model:

```bash
python models/noise_ablation.py --fold k
python models/noise_ablation.py --summary
```

The summary step runs on CPU from the saved predictions and writes `results/noise_ablation/summary.csv`.

**Final ensemble:** `python models/final_model.py --retrain`.

Every random step is seeded, but some GPU kernels (the attention backward pass, bf16 autocast) are not bitwise
deterministic, so retraining gives small run-to-run differences, even on the same hardware. The analyses in
`analysis/` are exactly reproducible from the saved predictions.

## External code and data

- **CASCADE** (Rupprecht et al., *Nature Neuroscience* 24, 2021): baseline, preprocessing and ground-truth
  database. `cascade2p/` is copied from the [official repository](https://github.com/HelmchenLabSoftware/Cascade)
  (license in `cascade2p/LICENSE`).
- **`src/cascade_data/`**: helper to download and index the CASCADE ground truth, provided by the hosting lab
  (Priestley group, EPFL). We did not write it; we only use its `download` command.
- **Libraries:** PyTorch, TensorFlow / Keras, NumPy, SciPy, h5py, matplotlib, pandas, Jupyter, PyYAML,
  ruamel.yaml.

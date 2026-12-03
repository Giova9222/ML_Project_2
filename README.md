# ML_Project_2 — Spike inference: transformer vs CASCADE

We predict spike rates from calcium imaging traces (ΔF/F) with a small
transformer and compare it with CASCADE (Helmchen lab). CASCADE is retrained on
exactly the same datasets as our model, so the comparison is fair.

## 1. Get the code

```bash
git clone <this repo> ML_Project_2
cd ML_Project_2
python -m venv ~/venvs/ml2
source ~/venvs/ml2/bin/activate
pip install -r requirements.txt
```

CASCADE itself is already included in `cascade2p/` (vendored, see
`cascade2p/VENDORED.md`), so there is nothing else to install.

## 2. Download the data

The ground truth comes from the CASCADE repository (`Ground_truth/`, one folder
per dataset, one `*_mini.mat` file per neuron). `src/cascade_data/cli.py`
downloads it into `data/raw/<dataset>/`, which is where the scripts look for it.

We need **all files** of these 25 datasets: DS02–DS21 and DS28–DS32.

```bash
# see what is available
python src/cascade_data/cli.py list

# download everything we use (all files, large)
python src/cascade_data/cli.py download \
  DS02-OGB1-2-m-V1 DS03-Cal520-m-S1 DS04-OGB1-zf-pDp DS05-Cal520-zf-pDp \
  DS06-GCaMP6f-zf-aDp DS07-GCaMP6f-zf-dD DS08-GCaMP6f-zf-OB \
  DS09-GCaMP6f-m-V1 DS10-GCaMP6f-m-V1-neuropil-corrected \
  DS11-GCaMP6f-m-V1-neuropil-corrected DS12-GCaMP6s-m-V1-neuropil-corrected \
  DS13-GCaMP6s-m-V1-neuropil-corrected DS14-GCaMP6s-m-V1 DS15-GCaMP6s-m-V1 \
  DS16-GCaMP6s-m-V1 DS17-GCaMP5k-m-V1 DS18-R-CaMP-m-CA3 DS19-R-CaMP-m-S1 \
  DS20-jRCaMP1a-m-V1 DS21-jGECO1a-m-V1 DS28-XCaMPgf-m-V1 DS29-GCaMP7f-m-V1 \
  DS30-GCaMP8f-m-V1 DS31-GCaMP8m-m-V1 DS32-GCaMP8s-m-V1 \
  --limit 1000000
```

Add `--dry-run` to preview without downloading. Re-running is safe: files that
already exist are skipped. `data/` is in `.gitignore`.

## 3. Run

`window_transformer.py` does everything for one test dataset: trains CASCADE on
the other 24 datasets (once, then reused), trains our model, and scores both.

- test sets: `DS04-OGB1-zf-pDp` (default) and `DS09-GCaMP6f-m-V1`
- validation set: `DS05-Cal520-zf-pDp`

On the Kuma cluster (EPFL), through Slurm:

```bash
sbatch slurm/window.sbatch
sbatch slurm/window.sbatch --test DS09-GCaMP6f-m-V1
```

Re-score saved models without training:

```bash
sbatch slurm/window.sbatch --no_train --use_members 5
```

Main options: `--test`, `--window` (frames per window, default 16),
`--members` (bagging ensemble size, default 5), `--epochs`, `--seed`, `--d`, `--layers`.

## 4. Where things go

| Path | What |
|---|---|
| `data/raw/<dataset>/` | downloaded ground truth |
| `work/gt_cascade_exc24_<test>/` | links to the 24 training datasets used by CASCADE |
| `work/window_trainset_*.npz` | cached training set for our model |
| `results/dataset_run/models/` | trained CASCADE models |
| `window_models/` | our model checkpoints (one file per ensemble member) |
| `plots/<run tag>/` | example trials, prediction vs ground truth |
| `logs/` | Slurm output, with the final scores |

Checkpoints, plots, logs and results are ignored by git.

## 5. Results (correlation per neuron)

| Test set | Ours (16 frames, 5 models) | CASCADE |
|---|---|---|
| DS04 (OGB-1) | 0.897 | 0.882 |
| DS09 (GCaMP6f) | 0.901 | 0.897 |

## Notes

- TensorFlow (CASCADE) and PyTorch (ours) don't load in the same process, so
  CASCADE always runs in a subprocess (`baseline_model.py`).
- `cascade2p/utils.py` caps the training set at 5M samples per noise level
  (lines 497–498). We changed it to use the `maximum_traces` argument so all 24
  datasets fit.

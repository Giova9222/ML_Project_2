"""CPU ridge regression baseline on raw 16-frame dF/F windows (4-fold CV).
Run from the repository root. Uses the saved splits in 'results/splits/', writes per-fold
predictions to 'results/predictions/', and summarizes metrics in
'results/summary/ridge_raw.csv'.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root, for 'models' and 'common'
from models import window_transformer as wt
from common import BROKEN, EDGE, WIN, INDICATOR, neuron_scores

RESULTS = Path("results")
FOLDS = range(4)
LAMBDAS = np.logspace(-6, 0, 7)  # L2 penalty grid for MSE plus lambda times squared weight norm


def fit_path(X, y):
    """Fit ridge models across 'LAMBDAS' using chunked sufficient statistics for bounded memory.
    Yields (lam, weights, bias) on the original feature scale for each penalty in 'LAMBDAS'.
    """
    # Accumulate second-order sufficient statistics in chunks to limit memory usage
    gram = np.zeros((WIN, WIN))
    cross = np.zeros(WIN)
    total = np.zeros(WIN)
    for start in range(0, len(y), 100_000):
        block = X[start:start + 100_000].astype(np.float64)
        gram += block.T @ block
        cross += block.T @ y[start:start + len(block)]
        total += block.sum(axis=0)

    # Standardize features and solve the normal equations for each penalty
    mu = total / len(y)
    intercept = y.mean(dtype=np.float64)
    cov = gram / len(y) - np.outer(mu, mu)
    sd = np.sqrt(np.maximum(cov.diagonal(), 0)) + 1e-6
    cov /= np.outer(sd, sd)
    rhs = (cross / len(y) - mu * intercept) / sd
    for lam in LAMBDAS:
        weights = np.linalg.solve(cov + lam * np.eye(WIN), rhs) / sd
        yield lam, weights, intercept - mu @ weights


def recordings(folders):
    """Load trials from 'folders', extract 'WIN' frame windows, and trim 'EDGE' frames."""
    trials = wt.load_recordings(folders, EDGE, WIN)
    X = np.concatenate([wt.windows(x, WIN)[EDGE:-EDGE] for _, _, x, _, _ in trials])
    y = np.concatenate([y[EDGE:-EDGE] for _, _, _, y, _ in trials])
    names = np.concatenate([np.repeat(n, len(x) - 2 * EDGE) for n, _, x, _, _ in trials])
    return X, y, names


def output_path(k):
    """Return the saved prediction path for fold 'k'."""
    return RESULTS / "predictions" / f"ridge_raw_fold{k}_seed0.npz"


def run_fold(k, tmp):
    """Fit the ridge baseline on fold 'k', tune 'lambda' on validation, and save test predictions."""
    # Recreate the saved train, validation, and test folder layout inside the temporary directory
    print(f"Fold {k}", flush=True)
    split = json.loads((RESULTS / "splits" / f"fold{k}_seed0.json").read_text())
    folders = {}
    for part, datasets in split.items():
        folders[part] = []
        for ds, files in datasets.items():
            folder = Path(tmp) / part / ds
            folder.mkdir(parents=True)
            folders[part].append(str(folder))
            for name in files:
                src = (Path("data/raw") / ds / name).resolve(strict=True)
                if os.name == "nt":
                    os.link(src, folder / name)
                else:
                    (folder / name).symlink_to(src)

    # Build the training set, verify dataset and noise coverage, and fit the penalty path
    np.random.seed(0)
    train = folders["train"]
    X, y, levels, datasets = wt.cascade_training_set(
        train, int(wt.CASCADE_SAMPLES / len(train)), 5_000_000, WIN)
    if len(np.unique(datasets)) != len(train) or set(np.unique(levels)) != set(wt.NOISE_LEVELS):
        raise RuntimeError("Missing training datasets or noise levels; inspect preprocessing logs.")
    path = list(fit_path(X, y))
    del X, y, levels, datasets

    # Select the penalty with the highest mean per-neuron validation correlation
    val, target, names = recordings(folders["val"])
    scores = []
    for lam, w, b in path:
        pred = np.maximum(val @ w + b, 0)
        corr = np.nanmean(list(neuron_scores(names, target, pred).values()))
        scores.append(corr)
        print(f"  lambda={lam:g} validation r={corr:.6f}")
    lam, w, b = path[np.nanargmax(scores)]

    # Evaluate on test recordings, check finiteness, and save predictions
    test, target, names = recordings(folders["test"])
    pred = np.maximum(test @ w + b, 0)
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite ridge predictions")
    out = output_path(k)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, neuron=names, target=target, ridge=pred, weights=w, bias=b,
                        penalty=lam, grid=LAMBDAS, validation=scores)
    print(f"  selected lambda={lam:g}, saved {out}", flush=True)

def summary():
    """Aggregate saved fold predictions into 'results/summary/ridge_raw.csv'.
    Reports per-fold and CV mean/SD correlations (All, GCaMP6, GCaMP8) and mean frame MSE (broken trials excluded),
    checking alignment with the main Transformer predictions when present.
    """
    # Load each fold's predictions, verify alignment, and compute per-group correlations and MSE
    rows = []
    for k in FOLDS:
        with np.load(output_path(k)) as data:
            names, target, pred = data["neuron"], data["target"], data["ridge"]
            # Noise levels come from the main run on the same frames; broken trials are excluded
            ref = RESULTS / "predictions" / f"fold{k}_seed0_bag5_cap5M_w16_seed0_d64_l3.npz"
            with np.load(ref) as other:
                np.testing.assert_array_equal(names, other["neuron"])
                np.testing.assert_allclose(target, other["target"], atol=1e-5)
                good = other["noise_level"] <= BROKEN
            names, target, pred = names[good], target[good], pred[good]
            scores = neuron_scores(names, target, pred)
            corr = [np.nanmean([v for n, v in scores.items() if INDICATOR[n[:4]].startswith(group)])
                    for group in ("", "GCaMP6", "GCaMP8")]
            rows.append([k, float(data["penalty"]), *corr, np.mean((pred - target) ** 2)])

    # Append CV summary rows, write the CSV table, and print it
    metrics = np.array(rows)[:, 2:]
    rows.append(["CV", "", *metrics[:, :3].mean(0), metrics[:, 3].mean()])
    rows.append(["SD", "", *metrics[:, :3].std(0, ddof=1), ""])
    out = RESULTS / "summary" / "ridge_raw.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "lambda", "All", "GCaMP6", "GCaMP8", "MSE"])
        writer.writerows(rows)
    print(out.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fold", type=int, choices=FOLDS, help="run only this fold")
    mode.add_argument("--summary", action="store_true", help="summarise four saved predictions")
    args = parser.parse_args()
    if not args.summary:
        for fold in FOLDS if args.fold is None else [args.fold]:
            with TemporaryDirectory() as tmp:
                run_fold(fold, tmp)
    if args.fold is None:
        summary()

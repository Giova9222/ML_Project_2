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
LAMBDAS = np.logspace(-6, 0, 7)  # penalty grid: MSE + lambda * ||w||^2


def fit_path(X, y):
    """Fit ridge models across 'LAMBDAS' using chunked sufficient statistics for bounded memory.
    Yields (lam, weights, bias) on the original feature scale for each penalty in 'LAMBDAS'.
    """
    # sufficient statistics, accumulated in chunks to keep memory bounded
    gram = np.zeros((WIN, WIN))
    cross = np.zeros(WIN)
    total = np.zeros(WIN)
    for start in range(0, len(y), 100_000):
        block = X[start:start + 100_000].astype(np.float64)
        gram += block.T @ block
        cross += block.T @ y[start:start + len(block)]
        total += block.sum(axis=0)

    # standardize, then solve the normal equations for each penalty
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
    X, y, names = [], [], []
    for name, _, dff, target, _ in wt.load_recordings(folders, EDGE, WIN):
        X.append(wt.windows(dff, WIN)[EDGE:-EDGE])
        y.append(target[EDGE:-EDGE])
        names.append(np.repeat(name, len(dff) - 2 * EDGE))
    return np.concatenate(X), np.concatenate(y), np.concatenate(names)


def output_path(k):
    """Return the saved prediction path for fold 'k'."""
    return RESULTS / "predictions" / f"ridge_raw_fold{k}_seed0.npz"


def run_fold(k, tmp):
    """Fit the ridge baseline on fold 'k', tune 'lambda' on validation, and save test predictions."""
    print(f"Fold {k}", flush=True)
    split = json.loads((RESULTS / "splits" / f"fold{k}_seed0.json").read_text())
    folders = wt.link_split(split, tmp)

    np.random.seed(0)
    train = folders["train"]
    per_dataset = int(wt.CASCADE_SAMPLES / len(train))
    X, y, levels, datasets = wt.cascade_training_set(train, per_dataset, 5_000_000, WIN)
    fits = list(fit_path(X, y))
    del X, y, levels, datasets

    # pick the penalty with the best validation correlation
    val, target, names = recordings(folders["val"])
    scores = []
    for lam, w, b in fits:
        pred = np.maximum(val @ w + b, 0)
        corr = np.nanmean(list(neuron_scores(names, target, pred).values()))
        scores.append(corr)
        print(f"  lambda={lam:g} validation r={corr:.6f}")
    lam, w, b = fits[np.nanargmax(scores)]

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
    rows = []
    for k in FOLDS:
        with np.load(output_path(k)) as data:
            names, target, pred = data["neuron"], data["target"], data["ridge"]
            # noise levels come from the main run, which covers the same frames
            ref = RESULTS / "predictions" / f"fold{k}_seed0_bag5_cap5M_w16_seed0_d64_l3.npz"
            with np.load(ref) as other:
                np.testing.assert_array_equal(names, other["neuron"])
                np.testing.assert_allclose(target, other["target"], atol=1e-5)
                good = other["noise_level"] <= BROKEN
            names, target, pred = names[good], target[good], pred[good]
            scores = neuron_scores(names, target, pred)
            corr = []
            for group in ("", "GCaMP6", "GCaMP8"):       # "" matches every neuron
                group_scores = [v for n, v in scores.items() if INDICATOR[n[:4]].startswith(group)]
                corr.append(np.nanmean(group_scores))
            mse = np.mean((pred - target) ** 2)
            rows.append([k, float(data["penalty"])] + corr + [mse])

    metrics = np.array(rows)[:, 2:]
    fold_corr, fold_mse = metrics[:, :3], metrics[:, 3]
    rows.append(["CV", ""] + list(fold_corr.mean(0)) + [fold_mse.mean()])
    rows.append(["SD", ""] + list(fold_corr.std(0, ddof=1)) + [""])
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
        folds = FOLDS if args.fold is None else [args.fold]
        for fold in folds:
            with TemporaryDirectory() as tmp:
                run_fold(fold, tmp)
    if args.fold is None:
        summary()

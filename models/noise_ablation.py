"""Noise-token ablation: train WindowTransformer with a constant noise level or compare all four folds.
Saves per-fold weights and predictions under 'results/noise_ablation/' and writes
'results/noise_ablation/summary.csv' comparing paired per-neuron correlations against the full model.

Usage:
    python models/noise_ablation.py --fold 0
    python models/noise_ablation.py --summary
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root, for 'models' and 'common'
from models import window_transformer as wt
from common import BROKEN, EDGE, WIN, INDICATOR, neuron_scores

OUT = Path("results/noise_ablation")
LEVEL = 4.5     # midpoint of levels 2-7


class ConstantNoise(wt.WindowTransformer):
    """WindowTransformer variant that replaces every input noise level with 'LEVEL'."""
    def forward(self, window, noise):
        return super().forward(window, torch.full_like(noise, LEVEL))


def config(k):
    """Return the training configuration for fold 'k', matching the main 4-fold CV run."""
    return SimpleNamespace(fold=k, split_seed=0, seed=0, members=5, window=WIN,
                           max_windows=5_000_000, d=64, layers=3, epochs=3)


def train(k):
    """Train the constant-noise ensemble on fold 'k' and save trimmed test predictions.
    Reuses the main CV split, data augmentation, and validation schedule, patching
    'WindowTransformer' with 'ConstantNoise'.
    """
    # Verify CUDA availability and set deterministic seeds
    if not torch.cuda.is_available():
        raise RuntimeError("Training needs CUDA")
    args = config(k)
    names = wt.run_names(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")

    # Recreate the CV split, verify it matches the reported run, and load train and validation data
    split = wt.make_split(names.split, args.split_seed, k)
    if split != json.loads(Path(f"results/splits/fold{k}_seed0.json").read_text()):
        raise ValueError(f"fold {k}: split differs from the reported run")
    folders = [f"{names.split}/train/{ds}" for ds in wt.ALL]
    val = wt.load_recordings([f"{names.split}/val/{ds}" for ds in split["val"]], EDGE, WIN)
    X, Y, noise, _ = wt.load_training_set(names.cache, folders, int(wt.CASCADE_SAMPLES / len(folders)),
                                           args.max_windows, WIN)

    # Train ablation members using the original training loop and save weights separately
    weights = OUT / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    names.model_path = str(weights / f"fold{k}.pt")
    with patch.object(wt, "WindowTransformer", ConstantNoise):
        members = wt.train_members(args, names, X, Y, noise, val, EDGE)
    alive = [m for m in members if m is not None]
    print(f"fold {k}: {len(alive)}/{args.members} members alive")
    if not alive:
        raise RuntimeError("No valid members")

    # Run ensemble inference on test recordings, trim edges, and save predictions
    test = wt.load_recordings([f"{names.split}/test/{ds}" for ds in split["test"]], EDGE, WIN)
    preds, targets, neurons = [], [], []
    for name, _, trace, target, _ in test:
        pred = np.mean([wt.predict_transformer(m, trace) for m in alive], axis=0)
        preds.append(wt.trim(pred, EDGE))
        targets.append(wt.trim(target, EDGE))
        neurons.append(np.repeat(name, len(preds[-1])))
    out = OUT / f"fold{k}.npz"
    np.savez_compressed(out, neuron=np.concatenate(neurons), target=np.concatenate(targets),
                        constant=np.concatenate(preds), level=LEVEL, members=len(alive))
    print("Saved", out)


def summary():
    """Compare paired per-neuron correlations between constant-noise and original models across folds.
    Evaluates overall, indicator-family, and noise-range subsets on identical test frames and
    writes 'results/noise_ablation/summary.csv'.
    """
    # Load aligned predictions per fold and accumulate paired neuron correlations by group
    from analysis.cross_validation import NOISE_RANGES
    groups = ["All", "GCaMP6", "GCaMP8", "Above 7", *NOISE_RANGES]
    scores = {g: [] for g in groups}
    for k in range(4):
        tag = wt.run_names(config(k)).tag
        with np.load(f"results/predictions/{tag}.npz") as ref, np.load(OUT / f"fold{k}.npz") as ab:
            n, y, noise = ref["neuron"], ref["target"], ref["noise_level"]
            np.testing.assert_array_equal(n, ab["neuron"])
            np.testing.assert_allclose(y, ab["target"], atol=1e-5)
            if ab["level"] != LEVEL:
                raise ValueError("Inconsistent noise level")
            print(f"fold {k}: {ab['members']} ablation members")
            fixed, normal = ab["constant"], ref["transformer"]
        masks = {"All": noise <= BROKEN, "Above 7": (noise > 7) & (noise <= BROKEN)}     # broken trials excluded
        masks.update({g: rule(noise) for g, rule in NOISE_RANGES.items()})
        for label, mask in masks.items():
            a = neuron_scores(n, y, fixed, mask)
            b = neuron_scores(n, y, normal, mask)
            both = [i for i in a if np.isfinite(a[i]) and np.isfinite(b[i])]
            for g in (["All", "GCaMP6", "GCaMP8"] if label == "All" else [label]):
                ids = [i for i in both if g == label or INDICATOR[i[:4]].startswith(g)]
                if not ids:
                    raise ValueError(f"fold {k}: no paired scores for {g}")
                scores[g].append([np.mean([a[i] for i in ids]), np.mean([b[i] for i in ids]), len(ids)])

    # Aggregate fold means, gains, and SDs, then write and print summary.csv
    with (OUT / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "neurons", "constant", "original", "gain", "gain_sd",
                         "gain_fold0", "gain_fold1", "gain_fold2", "gain_fold3"])
        for group, rows in scores.items():
            a, b, count = np.array(rows).T
            diff = b - a
            values = [a.mean(), b.mean(), diff.mean(), diff.std(ddof=1), *diff]
            writer.writerow([group, int(count.sum()), *[f"{v:.4f}" for v in values]])
    print((OUT / "summary.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", type=int, choices=range(4))
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summary()
    else:
        train(args.fold)

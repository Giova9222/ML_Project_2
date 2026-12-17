"""Noise-token ablation: train WindowTransformer with a constant noise level or compare all four folds.
Saves per-fold weights and predictions under 'results/noise_ablation/' and writes
'results/noise_ablation/summary.csv' comparing paired per-neuron correlations against the full model.

Usage:
    python models/noise_ablation.py --fold 0
    python models/noise_ablation.py --summary
"""
import argparse
import csv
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
    if not torch.cuda.is_available():
        raise RuntimeError("Training needs CUDA")
    args = config(k)
    names = wt.run_names(args)
    wt.seed_everything(args.seed)

    split = wt.make_split(names.split, args.split_seed, k)
    wt.check_split(split, k, args.split_seed)
    train_folders = [f"{names.split}/train/{ds}" for ds in wt.ALL]
    val_folders = [f"{names.split}/val/{ds}" for ds in split["val"]]
    val = wt.load_recordings(val_folders, EDGE, WIN)
    per_dataset = int(wt.CASCADE_SAMPLES / len(train_folders))
    X, Y, noise, _ = wt.load_training_set(names.cache, train_folders, per_dataset, args.max_windows, WIN)

    # same training loop as the main run, with the model class swapped
    weights = OUT / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    names.model_path = str(weights / f"fold{k}.pt")
    with patch.object(wt, "WindowTransformer", ConstantNoise):
        members = wt.train_members(args, names, X, Y, noise, val, EDGE)
    alive = [m for m in members if m is not None]
    print(f"fold {k}: {len(alive)}/{args.members} members alive")
    if not alive:
        raise RuntimeError("No valid members")

    test_folders = [f"{names.split}/test/{ds}" for ds in split["test"]]
    test = wt.load_recordings(test_folders, EDGE, WIN)
    preds, targets, neurons = [], [], []
    for name, _, trace, target, _ in test:
        member_preds = [wt.predict_transformer(m, trace) for m in alive]
        pred = np.mean(member_preds, axis=0)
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

        # broken trials excluded
        masks = {"All": noise <= BROKEN, "Above 7": (noise > 7) & (noise <= BROKEN)}
        for g, rule in NOISE_RANGES.items():
            masks[g] = rule(noise)

        for label, mask in masks.items():
            const = neuron_scores(n, y, fixed, mask)
            full = neuron_scores(n, y, normal, mask)
            both = [i for i in const if np.isfinite(const[i]) and np.isfinite(full[i])]
            if label == "All":
                subgroups = ["All", "GCaMP6", "GCaMP8"]
            else:
                subgroups = [label]
            for g in subgroups:
                ids = [i for i in both if g == label or INDICATOR[i[:4]].startswith(g)]
                if not ids:
                    raise ValueError(f"fold {k}: no paired scores for {g}")
                const_mean = np.mean([const[i] for i in ids])
                full_mean = np.mean([full[i] for i in ids])
                scores[g].append([const_mean, full_mean, len(ids)])

    with (OUT / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "neurons", "constant", "original", "gain", "gain_sd",
                         "gain_fold0", "gain_fold1", "gain_fold2", "gain_fold3"])
        for group, rows in scores.items():
            const, full, count = np.array(rows).T
            gain = full - const
            values = [const.mean(), full.mean(), gain.mean(), gain.std(ddof=1)] + list(gain)
            writer.writerow([group, int(count.sum())] + [f"{v:.4f}" for v in values])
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

"""Sanity checks on saved 4-fold CV and leave-one-dataset-out predictions."""
import numpy as np

from common import BROKEN, INDICATOR, neuron_scores
from .cross_validation import load_fold
from .utils import FOLDS, PREDICTIONS, RUN, SUMMARY, path, write_csv


def gain(neuron, target, preds, frames):
    """Return per-neuron paired correlation differences (Transformer minus CASCADE)."""
    t = neuron_scores(neuron, target, preds["Transformer"], frames)
    c = neuron_scores(neuron, target, preds["CASCADE"], frames)
    return [t[n] - c[n] for n in t if np.isfinite(t[n]) and np.isfinite(c[n])]


def sanity_checks(run=RUN):
    """Run sensitivity checks on CV and LODO predictions and save 'sanity_checks.csv'.
    Checks the effect of excluding DS09 (used for architecture selection) on CV and LODO gains,
    the impact of broken trials on fold MSE, and the share of GCaMP8 neurons among high-noise test trials.
    """
    cv = []         # mean CV gain per fold, with and without DS09
    high = []       # neurons with test trials above noise level 7
    rows = []
    for k in FOLDS:
        neuron, _, target, preds, trial, noise = load_fold(k, run, drop_broken=False)   # broken trials kept for the MSE check
        good = noise <= BROKEN
        # DS09 was used to choose the architecture
        keep = ~np.char.startswith(neuron, "DS09/")
        with_ds09 = np.mean(gain(neuron, target, preds, good))
        without_ds09 = np.mean(gain(neuron, target, preds, good & keep))
        cv.append([with_ds09, without_ds09])

        high.extend(np.unique(neuron[good & (noise > 7)]))
        if not good.all():
            print(f"fold {k}: {len(np.unique(trial[~good]))} trials above {BROKEN}")
            for model, pred in preds.items():
                err = (pred - target) ** 2
                rows.append([f"Fold {k} MSE, {model}", "noise <= 50", err.mean(), err[good].mean()])

    # LODO, with and without DS09
    lodo = {}
    for ds in INDICATOR:
        with np.load(path(PREDICTIONS, f"lodo_{ds}_seed0_{run}.npz")) as d:
            preds = {"Transformer": d["transformer"], "CASCADE": d["cascade"]}
            lodo[ds] = gain(d["neuron"], d["target"], preds, d["noise_level"] <= BROKEN)
    pooled = np.concatenate(list(lodo.values()))
    other = np.concatenate([v for ds, v in lodo.items() if ds != "DS09"])

    cv_with, cv_without = np.mean(cv, axis=0)
    rows.append(["CV gain", "without DS09", cv_with, cv_without])
    rows.append(["LODO gain", "without DS09", pooled.mean(), other.mean()])
    table = [[name, check, f"{a:.4f}", f"{b:.4f}"] for name, check, a, b in rows]
    n_gcamp8 = sum(INDICATOR[n[:4]].startswith("GCaMP8") for n in high)
    table.append(["Neurons above 7", "GCaMP8 only", len(high), n_gcamp8])
    write_csv(path(SUMMARY, "sanity_checks.csv"), ["metric", "change", "original", "after"], table)


if __name__ == "__main__":
    sanity_checks()

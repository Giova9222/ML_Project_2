"""A few checks on the saved CV and leave-one-dataset-out predictions."""
import numpy as np
from scipy.stats import wilcoxon
from common import BROKEN, INDICATOR, neuron_scores
from .cross_validation import load_fold
from .utils import FOLDS, PREDICTIONS, RUN, SUMMARY, path, write_csv


def gain(neuron, target, preds, frames):
    """Return the paired correlation differences (transformer minus CASCADE)."""
    t = neuron_scores(neuron, target, preds["Transformer"], frames)
    c = neuron_scores(neuron, target, preds["CASCADE"], frames)
    return [t[n] - c[n] for n in t if np.isfinite(t[n]) and np.isfinite(c[n])]


def sanity_checks(run=RUN):
    """Check the effect of DS09, broken trials and the choice of unit in the paired test."""
    cv, high, rows = [], [], []
    for k in FOLDS:
        neuron, _, target, preds, trial, noise = load_fold(k, run)
        # DS09 was used to choose the architecture
        keep = ~np.char.startswith(neuron, "DS09/")
        cv.append([np.mean(gain(neuron, target, preds, mask)) for mask in (None, keep)])

        good = noise <= BROKEN
        high.extend(np.unique(neuron[good & (noise > 7)]))
        if not good.all():
            print(f"fold {k}: {len(np.unique(trial[~good]))} trials above {BROKEN}")
            for model, pred in preds.items():
                err = (pred - target) ** 2
                rows.append([f"Fold {k} MSE, {model}", "noise <= 50", err.mean(), err[good].mean()])

    # Give each neuron the same weight in LODO, then repeat the test on dataset means
    lodo = {}
    for ds in INDICATOR:
        with np.load(path(PREDICTIONS, f"lodo_{ds}_seed0_{run}.npz")) as d:
            preds = {"Transformer": d["transformer"], "CASCADE": d["cascade"]}
            lodo[ds] = gain(d["neuron"], d["target"], preds, d["noise_level"] <= BROKEN)
    pooled = np.concatenate(list(lodo.values()))
    other = np.concatenate([v for ds, v in lodo.items() if ds != "DS09"])
    means = [np.mean(v) for v in lodo.values()]
    rows.append(["CV gain", "without DS09", *np.mean(cv, axis=0)])
    rows.append(["LODO gain", "without DS09", pooled.mean(), other.mean()])
    table = [[name, check, f"{a:.4f}", f"{b:.4f}"] for name, check, a, b in rows]
    table.append(["LODO Wilcoxon p", "datasets instead of neurons",
                  f"{wilcoxon(pooled).pvalue:.3g}", f"{wilcoxon(means).pvalue:.3g}"])
    table.append(["Neurons above 7", "GCaMP8 only", len(high),
                  sum(INDICATOR[n[:4]].startswith("GCaMP8") for n in high)])
    write_csv(path(SUMMARY, "sanity_checks.csv"), ["metric", "change", "original", "after"], table)


if __name__ == "__main__":
    sanity_checks()

"""Leave-one-dataset-out generalization analysis."""
import glob
import re

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from common import BROKEN, INDICATOR, neuron_scores
from .utils import COLORS, FIGURES, PREDICTIONS, RUN, STYLE, SUMMARY, path, save_figure, write_csv


def lodo(run=RUN, out=f"{SUMMARY}/lodo_by_dataset.csv", fig_out=f"{FIGURES}/lodo.pdf"):
    """Evaluate generalization to unseen datasets from 'window_transformer.py --lodo' runs.
    Computes per-neuron correlations, paired differences (transformer minus CASCADE), win counts,
    and p-values (Wilcoxon signed-rank) per held-out dataset (excluding broken trials), writes the summary CSV,
    and plots per-dataset paired differences (bars = mean, dots = individual neurons).
    """
    files = sorted(glob.glob(path(PREDICTIONS, f"lodo_*_seed0_{run}.npz")))
    rows = []
    per_neuron = {}     # paired differences per held-out dataset
    for file in files:
        ds = re.search(r"lodo_(DS\d+)", file).group(1)
        d = np.load(file)
        frames = d["noise_level"] <= BROKEN
        cascade = neuron_scores(d["neuron"], d["target"], d["cascade"], frames)
        transformer = neuron_scores(d["neuron"], d["target"], d["transformer"], frames)
        both = []
        for n in cascade:
            if np.isfinite(cascade[n]) and np.isfinite(transformer.get(n, np.nan)):
                both.append(n)
        c = np.array([cascade[n] for n in both])
        t = np.array([transformer[n] for n in both])
        diff = t - c
        per_neuron[ds] = diff

        p = np.nan
        if len(diff) > 1 and np.any(diff != 0):
            p = wilcoxon(diff).pvalue
        wins = f"{int((diff > 0).sum())}/{len(diff)}"
        rows.append([ds, INDICATOR.get(ds, ds), len(both), f"{c.mean():.4f}", f"{t.mean():.4f}",
                     f"{diff.mean():+.4f}", wins, f"{p:.3g}"])

    # all datasets pooled
    all_diff = np.concatenate(list(per_neuron.values()))
    p_all = ""
    if len(all_diff) > 1:
        p_all = f"{wilcoxon(all_diff).pvalue:.3g}"
    wins = f"{int((all_diff > 0).sum())}/{len(all_diff)}"
    rows.append(["All", "", len(all_diff), "", "", f"{all_diff.mean():+.4f}", wins, p_all])

    header = ["held_out", "indicator", "neurons", "cascade", "transformer", "difference",
              "transformer_better", "p_value"]
    write_csv(path(out), header, rows)
    for r in rows:
        print("  ".join(str(v) for v in r))

    datasets = list(per_neuron)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.45, 2.2))
        rng = np.random.default_rng(0)
        for i, ds in enumerate(datasets):
            diff = per_neuron[ds]
            jitter = rng.uniform(-0.18, 0.18, len(diff))
            ax.bar(i, diff.mean(), 0.6, color=COLORS["transformer"], alpha=0.6, zorder=2)
            ax.plot(i + jitter, diff, "o", ms=1.8, color="#333333", alpha=0.7, zorder=3)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xticks(range(len(datasets)))
        labels = []
        for ds in datasets:
            indicator = INDICATOR.get(ds, "").replace("GCaMP", "")
            labels.append(f"{ds[2:]}\n{indicator}\n{len(per_neuron[ds])}")
        ax.set_xticklabels(labels, fontsize=6)
        ax.text(-0.02, -0.03, "DS\nGCaMP\n$n$", transform=ax.transAxes, ha="right", va="top", fontsize=6,
                color="#555555")
        ax.set_ylabel("transformer - CASCADE\n(correlation per neuron)")
        ax.set_xlabel("held-out dataset (never seen in training)")
        fig.tight_layout()
        save_figure(fig, path(fig_out))
    print("saved", out, "and", fig_out)
    return fig

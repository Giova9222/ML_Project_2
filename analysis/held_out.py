"""Leave-one-dataset-out generalization analysis."""
import glob, re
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
    # Compute per-neuron correlations and paired differences for each held-out dataset
    files = sorted(glob.glob(path(PREDICTIONS, f"lodo_*_seed0_{run}.npz")))
    rows, per_neuron = [], {}
    for file in files:
        ds = re.search(r"lodo_(DS\d+)", file).group(1)
        d = np.load(file)
        frames = d["noise_level"] <= BROKEN
        sc = {m: neuron_scores(d["neuron"], d["target"], d[m], frames) for m in COLORS}
        both = [n for n in sc["cascade"]
                if np.isfinite(sc["cascade"][n]) and np.isfinite(sc["transformer"].get(n, np.nan))]
        c = np.array([sc["cascade"][n] for n in both])
        t = np.array([sc["transformer"][n] for n in both])
        diff = t - c
        per_neuron[ds] = diff
        p = wilcoxon(diff).pvalue if len(diff) > 1 and np.any(diff != 0) else np.nan
        rows.append([ds, INDICATOR.get(ds, ds), len(both), f"{c.mean():.4f}", f"{t.mean():.4f}", f"{diff.mean():+.4f}",
                     f"{int((diff > 0).sum())}/{len(diff)}", f"{p:.3g}"])

    # Pool paired differences across all datasets, save the summary table, and print results
    all_diff = np.concatenate(list(per_neuron.values()))
    rows.append(["All", "", len(all_diff), "", "", f"{all_diff.mean():+.4f}",
                 f"{int((all_diff > 0).sum())}/{len(all_diff)}",
                 f"{wilcoxon(all_diff).pvalue:.3g}" if len(all_diff) > 1 else ""])
    write_csv(path(out), ["held_out", "indicator", "neurons", "cascade", "transformer", "difference",
                          "transformer_better", "p_value"], rows)
    for r in rows:
        print("  ".join(str(v) for v in r))

    # Plot per-dataset paired differences (mean bars with scattered neuron dots) and save
    dss = list(per_neuron)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.45, 2.2))
        rng = np.random.default_rng(0)
        for i, ds in enumerate(dss):
            dfs = per_neuron[ds]
            ax.bar(i, dfs.mean(), 0.6, color=COLORS["transformer"], alpha=0.6, zorder=2)
            ax.plot(i + rng.uniform(-0.18, 0.18, len(dfs)), dfs, "o", ms=1.8, color="#333333", alpha=0.7, zorder=3)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xticks(range(len(dss)))
        ax.set_xticklabels([f"{ds[2:]}\n{INDICATOR.get(ds, '').replace('GCaMP', '')}\n{len(per_neuron[ds])}"
                            for ds in dss], fontsize=6)
        ax.text(-0.02, -0.03, "DS\nGCaMP\n$n$", transform=ax.transAxes, ha="right", va="top", fontsize=6,
                color="#555555")
        ax.set_ylabel("transformer - CASCADE\n(correlation per neuron)")
        ax.set_xlabel("held-out dataset (never seen in training)")
        fig.tight_layout()
        save_figure(fig, path(fig_out))
    print("saved", out, "and", fig_out)
    return fig

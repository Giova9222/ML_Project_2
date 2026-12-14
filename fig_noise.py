"""Quality vs noise level: correlation per neuron as a function of the noise level of the test trial,
CASCADE vs transformer (4-fold cross-validation).

The test trials are scored at their natural noise level (CASCADE's measure, column noise_level of the predictions),
grouped in bins. In each bin and fold the correlation is computed per neuron on its trials in that bin (as
make_tables.py does for its three ranges), then averaged over neurons. Top: mean +- std over folds. Bottom: paired
difference transformer - CASCADE (same neurons), mean +- std over folds. Gray band: training range (levels 2-7).

Only results/predictions/ is needed (no GPU, no .mat files).

    python fig_noise.py                       # -> report/figures/noise_levels.pdf + results/summary/cv_by_noise_bins.csv
    python fig_noise.py --bins 0 2 3 4 5 7 10 50     # finer bins above the training range
"""
import argparse, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="bag5_cap5M_w16_seed0_d64_l3", help="run tag without the foldK_seed0_ prefix")
parser.add_argument("--bins", type=float, nargs="+", default=[0, 2, 3, 4, 5, 7, 50],
                    help="edges of the noise-level bins (the last edge excludes broken recordings, as make_tables.py)")
parser.add_argument("--family", default=None, help="only GCaMP6 or GCaMP8 neurons")
parser.add_argument("--out", default="report/figures/noise_levels.pdf")
parser.add_argument("--table", default="results/summary/cv_by_noise_bins.csv")
args = parser.parse_args()

FOLDS = [0, 1, 2, 3]
MODELS = {"cascade": "CASCADE", "transformer": "Transformer"}
COLORS = {"cascade": "#257de0", "transformer": "#00b894"}
FAMILY = {"DS09": "GCaMP6", "DS10": "GCaMP6", "DS11": "GCaMP6", "DS12": "GCaMP6", "DS13": "GCaMP6", "DS14": "GCaMP6",
          "DS15": "GCaMP6", "DS16": "GCaMP6", "DS30": "GCaMP8", "DS31": "GCaMP8", "DS32": "GCaMP8"}
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
edges = np.array(args.bins)
labels = [f"<{edges[1]:g}" if i == 0 else (f">{edges[i]:g}" if i == len(edges) - 2 else f"{edges[i]:g}-{edges[i + 1]:g}")
          for i in range(len(edges) - 1)]


def neuron_scores(neuron, target, pred, frames):
    """{neuron: correlation} on the given frames, neurons with at least one spike (as make_tables.py)."""
    out = {}
    for n in np.unique(neuron[frames]):
        m = frames & (neuron == n)
        if target[m].std() > 0:
            out[n] = np.corrcoef(pred[m], target[m])[0, 1] if pred[m].std() > 0 else np.nan
    return out


mean = {m: np.full((len(FOLDS), len(labels)), np.nan) for m in MODELS}     # fold x bin
diff = np.full((len(FOLDS), len(labels)), np.nan)
neurons, trials = np.zeros(len(labels), int), np.zeros(len(labels), int)
for fi, k in enumerate(FOLDS):
    d = np.load(f"results/predictions/fold{k}_seed0_{args.run}.npz")
    neuron, target, noise, trial = d["neuron"], d["target"], d["noise_level"], d["trial"]
    keep = np.ones(len(neuron), bool) if args.family is None else \
        np.array([FAMILY.get(n[:4]) == args.family for n in neuron])
    for b in range(len(labels)):
        frames = keep & (noise >= edges[b]) & (noise < edges[b + 1])
        scores = {m: neuron_scores(neuron, target, d[m], frames) for m in MODELS}
        common = [n for n in scores["cascade"] if np.isfinite(scores["cascade"][n])
                  and np.isfinite(scores["transformer"].get(n, np.nan))]
        if not common:
            continue
        for m in MODELS:
            mean[m][fi, b] = np.mean([scores[m][n] for n in common])
        diff[fi, b] = np.mean([scores["transformer"][n] - scores["cascade"][n] for n in common])
        neurons[b] += len(common)
        trials[b] += len(np.unique(trial[frames]))

# ---------------- table ----------------

os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
with open(args.table, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["noise_level", "trials", "neurons", "cascade_mean", "cascade_std", "transformer_mean",
                "transformer_std", "diff_mean", "diff_std", "folds_with_transformer_better"])
    for b, lab in enumerate(labels):
        ok = np.isfinite(diff[:, b])
        w.writerow([lab, trials[b], neurons[b]] +
                   [f"{x:.4f}" for m in MODELS for x in (np.nanmean(mean[m][:, b]), np.nanstd(mean[m][:, b], ddof=1))] +
                   [f"{np.nanmean(diff[:, b]):+.4f}", f"{np.nanstd(diff[:, b], ddof=1):.4f}",
                    f"{int((diff[ok, b] > 0).sum())}/{int(ok.sum())}"])
print("saved", args.table)

# ---------------- figure ----------------

x = np.arange(len(labels))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 3.0), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
train = [i for i, lab in enumerate(labels) if edges[i] >= 2 and edges[i + 1] <= 7]
for ax in (a1, a2):
    if train:
        ax.axvspan(min(train) - 0.5, max(train) + 0.5, color="#eeeeee", zorder=0, lw=0)
for m, label in MODELS.items():
    a1.errorbar(x, np.nanmean(mean[m], 0), yerr=np.nanstd(mean[m], 0, ddof=1), marker="o", ms=3, lw=1,
                capsize=2, color=COLORS[m], label=label)
a1.set_ylabel("correlation per neuron")
a1.legend(frameon=False, fontsize=6, loc="lower left")
a1.text(np.mean(train) if train else 0, a1.get_ylim()[1], "training range", ha="center", va="top", fontsize=6,
        color="#777777")
a2.axhline(0, color="#333333", lw=0.7)
a2.errorbar(x, np.nanmean(diff, 0), yerr=np.nanstd(diff, 0, ddof=1), marker="o", ms=3, lw=1, capsize=2,
            color="#555555")
a2.set_ylabel("transformer\n− CASCADE")
a2.set_xticks(x)
a2.set_xticklabels([f"{lab}\n$n$={n}" for lab, n in zip(labels, neurons)], fontsize=6)
a2.set_xlabel("noise level of the test trial (% s$^{1/2}$)")
fig.tight_layout(h_pad=0.4)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
fig.savefig(args.out)
fig.savefig(args.out.rsplit(".", 1)[0] + ".png", dpi=300)
print("saved", args.out)

print("\nnoise    trials neurons  CASCADE         Transformer     difference (folds better)")
for b, lab in enumerate(labels):
    ok = np.isfinite(diff[:, b])
    print(f"{lab:8s} {trials[b]:6d} {neurons[b]:7d}  " +
          "  ".join(f"{np.nanmean(mean[m][:, b]):.3f}±{np.nanstd(mean[m][:, b], ddof=1):.3f}" for m in MODELS) +
          f"   {np.nanmean(diff[:, b]):+.3f}±{np.nanstd(diff[:, b], ddof=1):.3f} ({int((diff[ok, b] > 0).sum())}/{int(ok.sum())})")

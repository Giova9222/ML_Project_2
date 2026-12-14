"""Spike counting: windows with exactly 0, 1, 2 or 3 true spikes, predicted vs true spike count.

For every test trial, the frames are cut into consecutive windows of --win seconds. A window is kept if it
contains 0-3 true spikes and there is no true spike in the --guard seconds before and after it, so that the
smoothed rate of spikes outside the window does not leak in. The predicted spike count of a model is its rate
integrated over the window plus the two guard bands (the Gaussian smoothing, sigma 0.2 s, spreads one spike over
about +-0.4 s); the same sum of the ground-truth rate is reported as the ideal value (about 1 per spike).

  * Predicted vs true count, per model and indicator family: does the model count spikes (slope 1)?
  * 1 spike vs 0 spikes (Daniel's question): AUC = probability that a window with one isolated spike gets a higher
    predicted count than a window with none (0.5 = indistinguishable, 1 = perfect), per indicator, with a 95%
    bootstrap CI over neurons.

Predictions from results/predictions/fold<k>_seed0_<RUN>.npz, true spike times from the test .mat files in
data/raw (same alignment as fig2_traces.py). Nothing is retrained, no GPU.

    python fig_spike_counts.py                     # -> report/figures/spike_counts.pdf + results/summary/spike_counts*.csv
    python fig_spike_counts.py --win 1.0 --guard 0.4 --noise 2-7
"""
import argparse, csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from cascade2p import utils

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="bag5_cap5M_w16_seed0_d64_l3", help="run tag without the foldK_seed0_ prefix")
parser.add_argument("--win", type=float, default=1.0, help="window length (s)")
parser.add_argument("--guard", type=float, default=0.4, help="spike-free margin before and after the window (s)")
parser.add_argument("--max_count", type=int, default=3)
parser.add_argument("--noise", default="all", help="'all' or a range of the trial noise level, e.g. '2-7'")
parser.add_argument("--out", default="report/figures/spike_counts.pdf")
parser.add_argument("--tables", default="results/summary")
args = parser.parse_args()

FS, EDGE, WIN = 7.5, 32, 16                        # same as window_transformer.py
BROKEN = 50                                        # broken recordings (make_tables.py)
W, G = int(round(args.win * FS)), int(round(args.guard * FS))
MODELS = {"cascade": "CASCADE", "transformer": "Transformer"}
COLORS = {"cascade": "#257de0", "transformer": "#00b894"}     # as in the other report figures
INDICATOR = {"DS09": "GCaMP6f", "DS10": "GCaMP6f", "DS11": "GCaMP6f", "DS12": "GCaMP6s", "DS13": "GCaMP6s",
             "DS14": "GCaMP6s", "DS15": "GCaMP6s", "DS16": "GCaMP6s", "DS30": "GCaMP8f", "DS31": "GCaMP8m",
             "DS32": "GCaMP8s"}
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})


def load_fold(fold):
    """Predictions of one fold + true spike counts per frame of every test trial (as in fig2_traces.py)."""
    pred = np.load(f"results/predictions/fold{fold}_seed0_{args.run}.npz")
    first = np.flatnonzero(np.r_[True, np.diff(pred["trial"]) != 0])
    trial_neuron = list(pred["neuron"][first])
    names, counts = [], []
    for name in dict.fromkeys(trial_neuron):
        ds, file = name.split("/")
        path, = glob.glob(f"data/raw/{ds}-*/{file}")
        for rec in utils.load_recordings_from_file(path):
            t_new = np.arange(rec["t"][0], rec["t"][-1], 1 / FS)
            if len(t_new) > 2 * EDGE + WIN:
                c, _ = np.histogram(rec["spikes"], bins=np.append(t_new, t_new[-1] + 1 / FS))
                names.append(name)
                counts.append(c[EDGE:-EDGE])
    assert names == trial_neuron, "test trials do not match the predictions"
    for k in range(len(names)):
        assert len(counts[k]) == (pred["trial"] == k).sum(), f"trial {k}: length does not match the predictions"
    return pred, names, counts


def noise_ok(level):
    if level > BROKEN:
        return False
    if args.noise == "all":
        return True
    lo, hi = (float(x) for x in args.noise.split("-"))
    return lo <= level <= hi


# ---------------- windows ----------------

rows = []
for fold in range(4):
    pred, names, counts = load_fold(fold)
    for k, c in enumerate(counts):
        sel = np.flatnonzero(pred["trial"] == k)
        level = float(pred["noise_level"][sel[0]])
        if not noise_ok(level):
            continue
        p = {m: pred[m][sel] for m in MODELS}
        gt = pred["target"][sel]
        for a in range(G, len(c) - W - G + 1, W):                  # consecutive windows, guard inside the trial
            n = int(c[a:a + W].sum())
            if n > args.max_count or c[a - G:a].sum() or c[a + W:a + W + G].sum():
                continue
            span = slice(a - G, a + W + G)
            ds = names[k][:4]
            rows.append(dict(fold=fold, neuron=names[k], dataset=ds, indicator=INDICATOR.get(ds, ds),
                             family=INDICATOR.get(ds, ds)[:6], trial=k, noise_level=level, true_spikes=n,
                             ground_truth=float(gt[span].sum()),
                             **{m: float(np.nansum(p[m][span])) for m in MODELS}))
print(f"{len(rows)} windows of {W} frames ({W / FS:.2f} s) with a {G}-frame guard")

col = lambda key, rs: np.array([r[key] for r in rs])


def neuron_means(rs, model, n):
    """Mean predicted count per neuron for windows with n true spikes (each neuron weighs the same)."""
    by = {}
    for r in rs:
        if r["true_spikes"] == n:
            by.setdefault(r["neuron"], []).append(r[model])
    return np.array([np.mean(v) for v in by.values()])


def auc(rs, model):
    one = col(model, [r for r in rs if r["true_spikes"] == 1])
    zero = col(model, [r for r in rs if r["true_spikes"] == 0])
    if not len(one) or not len(zero):
        return np.nan
    return mannwhitneyu(one, zero).statistic / (len(one) * len(zero))


def auc_ci(rs, model, n_boot=500, seed=0):
    """95% CI of the AUC, resampling neurons (windows of the same neuron are not independent)."""
    rng = np.random.default_rng(seed)
    by = {}
    for r in rs:
        by.setdefault(r["neuron"], []).append(r)
    neurons = list(by)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(neurons), len(neurons))
        vals.append(auc([r for i in pick for r in by[neurons[i]]], model))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    return (np.quantile(vals, 0.025), np.quantile(vals, 0.975)) if len(vals) else (np.nan, np.nan)


def auc_diff_ci(rs, n_boot=500, seed=0):
    """Transformer - CASCADE AUC with a 95% CI, both models on the same resampled neurons (paired)."""
    rng = np.random.default_rng(seed)
    by = {}
    for r in rs:
        by.setdefault(r["neuron"], []).append(r)
    neurons = list(by)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(neurons), len(neurons))
        sample = [r for i in pick for r in by[neurons[i]]]
        vals.append(auc(sample, "transformer") - auc(sample, "cascade"))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    d = auc(rs, "transformer") - auc(rs, "cascade")
    return (d,) + ((np.quantile(vals, 0.025), np.quantile(vals, 0.975)) if len(vals) else (np.nan, np.nan))


# ---------------- tables ----------------

groups = {"All": rows, "GCaMP6": [r for r in rows if r["family"] == "GCaMP6"],
          "GCaMP8": [r for r in rows if r["family"] == "GCaMP8"]}
for ind in sorted(set(r["indicator"] for r in rows)):
    groups[ind] = [r for r in rows if r["indicator"] == ind]

count_table, auc_table = [], []
for g, rs in groups.items():
    for n in range(args.max_count + 1):
        sub = [r for r in rs if r["true_spikes"] == n]
        if not sub:
            continue
        line = [g, n, len(sub), len({r["neuron"] for r in sub}), f"{np.mean(col('ground_truth', sub)):.3f}"]
        for m in MODELS:
            nm = neuron_means(rs, m, n)
            line += [f"{np.mean(col(m, sub)):.3f}", f"{np.median(col(m, sub)):.3f}",
                     f"{nm.mean():.3f}", f"{nm.std(ddof=1) / np.sqrt(len(nm)) if len(nm) > 1 else np.nan:.3f}"]
        count_table.append(line)
    line = [g, sum(r["true_spikes"] == 1 for r in rs), sum(r["true_spikes"] == 0 for r in rs),
            len({r["neuron"] for r in rs if r["true_spikes"] == 1})]
    for m in MODELS:
        lo, hi = auc_ci(rs, m)
        line += [f"{auc(rs, m):.3f}", f"{lo:.3f}", f"{hi:.3f}"]
    d, lo, hi = auc_diff_ci(rs)
    line += [f"{d:+.3f}", f"{lo:+.3f}", f"{hi:+.3f}"]
    auc_table.append(line)

os.makedirs(args.tables, exist_ok=True)
suffix = "" if args.noise == "all" else f"_noise{args.noise}"
with open(f"{args.tables}/spike_counts{suffix}.csv", "w", newline="") as f:
    csv.writer(f).writerows([["group", "true_spikes", "windows", "neurons", "ground_truth_mean"] +
                             [f"{m}_{s}" for m in MODELS for s in ("mean", "median", "neuron_mean", "neuron_sem")]]
                            + count_table)
with open(f"{args.tables}/single_spike_auc{suffix}.csv", "w", newline="") as f:
    csv.writer(f).writerows([["group", "windows_1_spike", "windows_0_spikes", "neurons_with_1_spike"] +
                             [f"{m}_{s}" for m in MODELS for s in ("auc", "ci_low", "ci_high")] +
                             ["diff_transformer_minus_cascade", "diff_ci_low", "diff_ci_high"]] + auc_table)

# ---------------- figure ----------------

fams = ["GCaMP6", "GCaMP8"]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.15]})
counts_x = np.arange(args.max_count + 1)
for ax, fam in zip(axes[:2], fams):
    rs = groups[fam]
    for i, m in enumerate(MODELS):
        data = [col(m, [r for r in rs if r["true_spikes"] == n]) for n in counts_x]
        pos = counts_x + (i - 0.5) * 0.32
        bp = ax.boxplot([d if len(d) else [np.nan] for d in data], positions=pos, widths=0.26,
                        showfliers=False, patch_artist=True, manage_ticks=False, medianprops=dict(color="black", lw=0.8),
                        whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
        for b in bp["boxes"]:
            b.set(facecolor=COLORS[m], alpha=0.85)
        means = [neuron_means(rs, m, n).mean() if len(d) else np.nan for n, d in zip(counts_x, data)]
        ax.plot(pos, means, "D", color="black", ms=2.5, zorder=5)
    gt = [np.mean(col("ground_truth", [r for r in rs if r["true_spikes"] == n])) for n in counts_x]
    ax.plot(counts_x, counts_x, ls="--", color="#888888", lw=0.8, zorder=0)
    ax.set_xticks(counts_x, [str(n) for n in counts_x])
    ax.set_xlim(-0.6, args.max_count + 0.6)
    ax.set_xlabel("true spikes in the window")
    n_neur = len({r["neuron"] for r in rs})
    ax.set_title(f"{fam} ({n_neur} neurons)", fontsize=7)
axes[0].set_ylabel("predicted spike count")

ax = axes[2]                                       # AUC 1 vs 0 spikes per indicator
inds = [g for g in groups if g.startswith("GCaMP") and len(g) > 6]
x = np.arange(len(inds))
for i, m in enumerate(MODELS):
    a = np.array([auc(groups[g], m) for g in inds])
    ci = np.array([auc_ci(groups[g], m) for g in inds])
    ax.bar(x + (i - 0.5) * 0.36, a, 0.34, color=COLORS[m], label=MODELS[m],
           yerr=[a - ci[:, 0], ci[:, 1] - a], error_kw=dict(elinewidth=0.6, capsize=1.5, ecolor="#444444"))
ax.axhline(0.5, color="#888888", lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels([g.replace("GCaMP", "") for g in inds])
ax.set_ylim(0.4, 1.0)
ax.set_ylabel("AUC, 1 spike vs none")
ax.set_xlabel("GCaMP indicator")
ax.set_title("single-spike detection", fontsize=7)
handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[m]) for m in MODELS] + \
          [plt.Line2D([], [], ls="--", color="#888888"), plt.Line2D([], [], marker="D", color="black", ls="none", ms=2.5)]
fig.legend(handles, list(MODELS.values()) + ["perfect count", "mean over neurons"], frameon=False, ncol=4,
           fontsize=6, loc="upper center")
fig.tight_layout(rect=(0, 0, 1, 0.9))
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
fig.savefig(args.out)
fig.savefig(args.out.rsplit(".", 1)[0] + ".png", dpi=300)
print("saved", args.out)

# ---------------- numbers for the text ----------------

for g in ["All"] + fams:
    rs = groups[g]
    print(f"\n{g}: mean predicted count by true count (mean over neurons; ideal = ground truth sum)")
    for n in counts_x:
        sub = [r for r in rs if r["true_spikes"] == n]
        if sub:
            print(f"  {n} spikes ({len(sub)} windows): ground truth {np.mean(col('ground_truth', sub)):.2f}  " +
                  "  ".join(f"{MODELS[m]} {neuron_means(rs, m, n).mean():.2f}" for m in MODELS))
print("\nAUC 1 spike vs none (95% CI over neurons):")
for line in auc_table:
    print(f"  {line[0]:8s} {line[1]:5d} single-spike windows: " +
          "  ".join(f"{MODELS[m]} {line[4 + 3 * i]} [{line[5 + 3 * i]}, {line[6 + 3 * i]}]" for i, m in enumerate(MODELS)) +
          f"   difference {line[10]} [{line[11]}, {line[12]}]")

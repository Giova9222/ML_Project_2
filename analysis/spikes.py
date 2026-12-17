"""Spike-count calibration and isolated single-spike detection (AUC) analyses for CASCADE vs Transformer."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu

from common import BROKEN, FS, INDICATOR, load_fold_with_spikes
from .utils import COLORS, FIGURES, FOLDS, RUN, STYLE, SUMMARY, path, save_figure, write_csv

SPIKE_MODELS = {"cascade": "CASCADE", "transformer": "Transformer"}


def _col(key, rs):
    return np.array([r[key] for r in rs])


def _by_neuron(rs):
    """Group window records by neuron ID."""
    by = {}
    for r in rs:
        by.setdefault(r["neuron"], []).append(r)
    return by


def _neuron_means(rs, model, n):
    """Compute mean predicted count per neuron for windows with 'n' true spikes."""
    by = {}
    for r in rs:
        if r["true_spikes"] == n:
            by.setdefault(r["neuron"], []).append(r[model])
    return np.array([np.mean(v) for v in by.values()])


def _auc(rs, model):
    """Compute AUC for distinguishing 1-spike windows from 0-spike windows."""
    one = _col(model, [r for r in rs if r["true_spikes"] == 1])
    zero = _col(model, [r for r in rs if r["true_spikes"] == 0])
    if not len(one) or not len(zero):
        return np.nan
    return mannwhitneyu(one, zero).statistic / (len(one) * len(zero))


def _bootstrap_ci(rs, stat, n_boot=500, seed=0):
    """Compute a 95% bootstrap CI for 'stat' by resampling neurons with replacement."""
    rng = np.random.default_rng(seed)
    by = _by_neuron(rs)
    neurons = list(by)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(neurons), len(neurons))
        sample = []
        for i in pick:
            sample.extend(by[neurons[i]])
        vals.append(stat(sample))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return np.nan, np.nan
    return np.quantile(vals, 0.025), np.quantile(vals, 0.975)


def _auc_ci(rs, model):
    """Compute the 95% neuron-bootstrap CI for a model's single-spike AUC."""
    def auc(sample):
        return _auc(sample, model)

    return _bootstrap_ci(rs, auc)


def _auc_diff_ci(rs):
    """Compute the paired AUC difference (Transformer minus CASCADE) with a 95% neuron-bootstrap CI."""
    def diff(sample):
        return _auc(sample, "transformer") - _auc(sample, "cascade")

    return (diff(rs),) + _bootstrap_ci(rs, diff)


def spike_windows(run=RUN, win=1.0, guard=0.4, max_count=3, noise="all"):
    """Extract isolated test windows of 'win' seconds with 0 to 'max_count' true spikes.
    Splits test trials into consecutive windows, keeping only those with zero spikes in the
    'guard' seconds before and after so outside spikes do not leak into the smoothed rate.
    Predicted and ground-truth counts sum the rate over the window plus both guard bands
    (matching the 0.2 s Gaussian smoothing kernel). Pass 'noise' as 'all' or a
    'min-max' range string to filter trials by noise level (broken trials are always excluded).
    """
    W = int(round(win * FS))
    G = int(round(guard * FS))

    def noise_ok(level):
        if level > BROKEN:
            return False
        if noise == "all":
            return True
        lo, hi = noise.split("-")
        return float(lo) <= level <= float(hi)

    rows = []
    for fold in FOLDS:
        pred, names, counts = load_fold_with_spikes(fold, run)
        for k, c in enumerate(counts):
            sel = np.flatnonzero(pred["trial"] == k)
            level = float(pred["noise_level"][sel[0]])
            if not noise_ok(level):
                continue
            p = {m: pred[m][sel] for m in SPIKE_MODELS}
            gt = pred["target"][sel]
            ds = names[k][:4]
            indicator = INDICATOR.get(ds, ds)
            for a in range(G, len(c) - W - G + 1, W):        # non-overlapping windows with guard bands inside the trial
                n = int(c[a:a + W].sum())
                spikes_around = c[a - G:a].sum() or c[a + W:a + W + G].sum()
                if n > max_count or spikes_around:
                    continue
                span = slice(a - G, a + W + G)
                row = dict(fold=fold, neuron=names[k], dataset=ds, indicator=indicator, family=indicator[:6],
                           trial=k, noise_level=level, true_spikes=n, ground_truth=float(gt[span].sum()))
                for m in SPIKE_MODELS:
                    row[m] = float(np.nansum(p[m][span]))
                rows.append(row)
    print(f"{len(rows)} windows of {W} frames ({W / FS:.2f} s) with a {G}-frame guard")
    return rows


def spike_counts(run=RUN, win=1.0, guard=0.4, max_count=3, noise="all", out=f"{FIGURES}/spike_counts.pdf",
                 tables=SUMMARY):
    """Evaluate predicted vs true spike counts (0 to 'max_count') and single-spike detection AUC.
    Computes count statistics per family and indicator, plus 1 vs 0 spike AUC with 95%
    neuron-bootstrap CIs. Writes 'spike_counts.csv' and 'single_spike_auc.csv' (with a
    '_noise' suffix when 'noise' is not 'all') and saves a three-panel summary figure.
    """
    rows = spike_windows(run, win, guard, max_count, noise)
    models = SPIKE_MODELS
    groups = {"All": rows}
    for fam in ("GCaMP6", "GCaMP8"):
        groups[fam] = [r for r in rows if r["family"] == fam]
    for ind in sorted(set(r["indicator"] for r in rows)):
        groups[ind] = [r for r in rows if r["indicator"] == ind]

    count_table, auc_table = [], []
    for g, rs in groups.items():
        for n in range(max_count + 1):
            sub = [r for r in rs if r["true_spikes"] == n]
            if not sub:
                continue
            n_neurons = len({r["neuron"] for r in sub})
            line = [g, n, len(sub), n_neurons, f"{np.mean(_col('ground_truth', sub)):.3f}"]
            for m in models:
                pred = _col(m, sub)
                nm = _neuron_means(rs, m, n)
                if len(nm) > 1:
                    sem = nm.std(ddof=1) / np.sqrt(len(nm))
                else:
                    sem = np.nan
                line += [f"{np.mean(pred):.3f}", f"{np.median(pred):.3f}", f"{nm.mean():.3f}", f"{sem:.3f}"]
            count_table.append(line)

        ones = [r for r in rs if r["true_spikes"] == 1]
        n_zero = sum(r["true_spikes"] == 0 for r in rs)
        line = [g, len(ones), n_zero, len({r["neuron"] for r in ones})]
        for m in models:
            lo, hi = _auc_ci(rs, m)
            line += [f"{_auc(rs, m):.3f}", f"{lo:.3f}", f"{hi:.3f}"]
        d, lo, hi = _auc_diff_ci(rs)
        line += [f"{d:+.3f}", f"{lo:+.3f}", f"{hi:+.3f}"]
        auc_table.append(line)

    suffix = "" if noise == "all" else f"_noise{noise}"
    count_header = ["group", "true_spikes", "windows", "neurons", "ground_truth_mean"]
    auc_header = ["group", "windows_1_spike", "windows_0_spikes", "neurons_with_1_spike"]
    for m in models:
        count_header += [f"{m}_mean", f"{m}_median", f"{m}_neuron_mean", f"{m}_neuron_sem"]
        auc_header += [f"{m}_auc", f"{m}_ci_low", f"{m}_ci_high"]
    auc_header += ["diff_transformer_minus_cascade", "diff_ci_low", "diff_ci_high"]
    write_csv(path(tables, f"spike_counts{suffix}.csv"), count_header, count_table)
    write_csv(path(tables, f"single_spike_auc{suffix}.csv"), auc_header, auc_table)

    # panels 1-2: predicted vs true counts per family, panel 3: single-spike AUC
    fams = ["GCaMP6", "GCaMP8"]
    counts_x = np.arange(max_count + 1)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.15]})
        for ax, fam in zip(axes[:2], fams):
            rs = groups[fam]
            for i, m in enumerate(models):
                data = [_col(m, [r for r in rs if r["true_spikes"] == n]) for n in counts_x]
                boxes = []
                means = []
                for n, d in zip(counts_x, data):
                    if len(d):
                        boxes.append(d)
                        means.append(_neuron_means(rs, m, n).mean())
                    else:                       # no window with this count: empty box
                        boxes.append([np.nan])
                        means.append(np.nan)
                pos = counts_x + (i - 0.5) * 0.32
                bp = ax.boxplot(boxes, positions=pos, widths=0.26, showfliers=False, patch_artist=True,
                                manage_ticks=False, medianprops=dict(color="black", lw=0.8),
                                whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
                for b in bp["boxes"]:
                    b.set(facecolor=COLORS[m], alpha=0.85)
                ax.plot(pos, means, "D", color="black", ms=2.5, zorder=5)
            ax.plot(counts_x, counts_x, ls="--", color="#888888", lw=0.8, zorder=0)
            ax.set_xticks(counts_x, [str(n) for n in counts_x])
            ax.set_xlim(-0.6, max_count + 0.6)
            ax.set_xlabel("true spikes in the window")
            ax.set_title(f"{fam} ({len({r['neuron'] for r in rs})} neurons)", fontsize=7)
        axes[0].set_ylabel("predicted spike count")

        ax = axes[2]
        inds = [g for g in groups if g.startswith("GCaMP") and len(g) > 6]
        x = np.arange(len(inds))
        for i, m in enumerate(models):
            auc = np.array([_auc(groups[g], m) for g in inds])
            bounds = np.array([_auc_ci(groups[g], m) for g in inds])
            yerr = [auc - bounds[:, 0], bounds[:, 1] - auc]
            ax.bar(x + (i - 0.5) * 0.36, auc, 0.34, color=COLORS[m], label=models[m], yerr=yerr,
                   error_kw=dict(elinewidth=0.6, capsize=1.5, ecolor="#444444"))
        ax.axhline(0.5, color="#888888", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([g.replace("GCaMP", "") for g in inds])
        ax.set_ylim(0.4, 1.0)
        ax.set_ylabel("AUC, 1 spike vs none")
        ax.set_xlabel("GCaMP indicator")
        ax.set_title("single-spike detection", fontsize=7)
        handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[m]) for m in models]
        handles.append(Line2D([], [], ls="--", color="#888888"))
        handles.append(Line2D([], [], marker="D", color="black", ls="none", ms=2.5))
        labels = list(models.values()) + ["perfect count", "mean over neurons"]
        fig.legend(handles, labels, frameon=False, ncol=4, fontsize=6, loc="upper center")
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save_figure(fig, path(out))
    print("saved", out)

    for g in ["All"] + fams:
        rs = groups[g]
        print(f"\n{g}: mean predicted count by true count (mean over neurons; ideal = ground truth sum)")
        for n in counts_x:
            sub = [r for r in rs if r["true_spikes"] == n]
            if not sub:
                continue
            gt_mean = np.mean(_col("ground_truth", sub))
            parts = [f"{models[m]} {_neuron_means(rs, m, n).mean():.2f}" for m in models]
            print(f"  {n} spikes ({len(sub)} windows): ground truth {gt_mean:.2f}  " + "  ".join(parts))

    print("\nAUC 1 spike vs none (95% CI over neurons):")
    for line in auc_table:
        parts = []
        for i, m in enumerate(models):
            auc, lo, hi = line[4 + 3 * i:7 + 3 * i]
            parts.append(f"{models[m]} {auc} [{lo}, {hi}]")
        print(f"  {line[0]:8s} {line[1]:5d} single-spike windows: " + "  ".join(parts) +
              f"   difference {line[10]} [{line[11]}, {line[12]}]")
    return fig


def spike_count_calibration(run=RUN, max_count=3, out=f"{FIGURES}/spike_count_calibration.pdf"):
    """Plot predicted vs true spike counts in 1 s windows, all test neurons pooled (windows of 'spike_windows').
    Boxes = 25th-75th percentile of the windows, line = median, whiskers = 10th-90th percentile,
    diamonds = mean over neurons, dashed = perfect count.
    """
    rows = spike_windows(run, max_count=max_count)
    counts_x = np.arange(max_count + 1)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.3, 2.3))
        # one box per model and true count, side by side
        for i, m in enumerate(SPIKE_MODELS):
            data = [_col(m, [r for r in rows if r["true_spikes"] == n]) for n in counts_x]
            pos = counts_x + (i - 0.5) * 0.32
            bp = ax.boxplot(data, positions=pos, widths=0.26, showfliers=False, patch_artist=True,
                            manage_ticks=False, whis=(10, 90), medianprops=dict(color="black", lw=0.8),
                            whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
            for box in bp["boxes"]:
                box.set(facecolor=COLORS[m], alpha=0.85)
            means = [_neuron_means(rows, m, n).mean() for n in counts_x]
            ax.plot(pos, means, "D", color="black", ms=2.5, zorder=5)
        ax.plot(counts_x, counts_x, ls="--", color="#888888", lw=0.8, zorder=0)
        ax.set_xticks(counts_x, [str(n) for n in counts_x])
        ax.set_xlim(-0.6, max_count + 0.6)
        ax.set_xlabel("true spikes in a 1 s window")
        ax.set_ylabel("predicted spike count")
        handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[m]) for m in SPIKE_MODELS]
        handles.append(Line2D([], [], ls="--", color="#888888"))
        handles.append(Line2D([], [], marker="D", color="black", ls="none", ms=2.5))
        labels = list(SPIKE_MODELS.values()) + ["perfect count", "mean over neurons"]
        ax.legend(handles, labels, frameon=False, fontsize=6, loc="upper left")
        fig.tight_layout()
        save_figure(fig, path(out))
    print("saved", out)
    return fig

"""Spike-count calibration and isolated single-spike detection (AUC) analyses for CASCADE vs Transformer."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu
from common import BROKEN, FS, INDICATOR, load_fold_with_spikes
from .utils import COLORS, FIGURES, FOLDS, RUN, STYLE, SUMMARY, path, save_figure, write_csv

SPIKE_MODELS = {"cascade": "CASCADE", "transformer": "Transformer"}
_col = lambda key, rs: np.array([r[key] for r in rs])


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
        vals.append(stat([r for i in pick for r in by[neurons[i]]]))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    return (np.quantile(vals, 0.025), np.quantile(vals, 0.975)) if len(vals) else (np.nan, np.nan)


def _auc_ci(rs, model):
    """Compute the 95% neuron-bootstrap CI for a model's single-spike AUC."""
    return _bootstrap_ci(rs, lambda sample: _auc(sample, model))


def _auc_diff_ci(rs):
    """Compute the paired AUC difference (Transformer minus CASCADE) with a 95% neuron-bootstrap CI."""
    diff = lambda sample: _auc(sample, "transformer") - _auc(sample, "cascade")
    return (diff(rs),) + _bootstrap_ci(rs, diff)


def spike_windows(run=RUN, win=1.0, guard=0.4, max_count=3, noise="all"):
    """Extract isolated test windows of 'win' seconds with 0 to 'max_count' true spikes.
    Splits test trials into consecutive windows, keeping only those with zero spikes in the
    'guard' seconds before and after so outside spikes do not leak into the smoothed rate.
    Predicted and ground-truth counts sum the rate over the window plus both guard bands
    (matching the 0.2 s Gaussian smoothing kernel). Pass 'noise' as 'all' or a
    'min-max' range string to filter trials by noise level (broken trials are always excluded).
    """
    W, G = int(round(win * FS)), int(round(guard * FS))

    # Filter out broken recordings and trials outside the requested noise range
    def noise_ok(level):
        if level > BROKEN:
            return False
        if noise == "all":
            return True
        lo, hi = (float(x) for x in noise.split("-"))
        return lo <= level <= hi

    # Collect isolated windows across all folds and sum predicted and target rates over each span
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
            for a in range(G, len(c) - W - G + 1, W):        # non-overlapping windows with guard bands inside the trial
                n = int(c[a:a + W].sum())
                if n > max_count or c[a - G:a].sum() or c[a + W:a + W + G].sum():
                    continue
                span = slice(a - G, a + W + G)
                ds = names[k][:4]
                rows.append(dict(fold=fold, neuron=names[k], dataset=ds, indicator=INDICATOR.get(ds, ds),
                                 family=INDICATOR.get(ds, ds)[:6], trial=k, noise_level=level, true_spikes=n,
                                 ground_truth=float(gt[span].sum()),
                                 **{m: float(np.nansum(p[m][span])) for m in SPIKE_MODELS}))
    print(f"{len(rows)} windows of {W} frames ({W / FS:.2f} s) with a {G}-frame guard")
    return rows


def spike_counts(run=RUN, win=1.0, guard=0.4, max_count=3, noise="all", out=f"{FIGURES}/spike_counts.pdf",
                 tables=SUMMARY):
    """Evaluate predicted vs true spike counts (0 to 'max_count') and single-spike detection AUC.
    Computes count statistics per family and indicator, plus 1 vs 0 spike AUC with 95%
    neuron-bootstrap CIs. Writes 'spike_counts.csv' and 'single_spike_auc.csv' (with a
    '_noise' suffix when 'noise' is not 'all') and saves a three-panel summary figure.
    """
    # Extract isolated test windows and group them by family and indicator
    rows = spike_windows(run, win, guard, max_count, noise)
    models = SPIKE_MODELS
    groups = {"All": rows, "GCaMP6": [r for r in rows if r["family"] == "GCaMP6"],
              "GCaMP8": [r for r in rows if r["family"] == "GCaMP8"]}
    for ind in sorted(set(r["indicator"] for r in rows)):
        groups[ind] = [r for r in rows if r["indicator"] == ind]

    # Compute spike-count summaries and single-spike AUC with 95% CIs for each group
    count_table, auc_table = [], []
    for g, rs in groups.items():
        for n in range(max_count + 1):
            sub = [r for r in rs if r["true_spikes"] == n]
            if not sub:
                continue
            line = [g, n, len(sub), len({r["neuron"] for r in sub}), f"{np.mean(_col('ground_truth', sub)):.3f}"]
            for m in models:
                nm = _neuron_means(rs, m, n)
                line += [f"{np.mean(_col(m, sub)):.3f}", f"{np.median(_col(m, sub)):.3f}",
                         f"{nm.mean():.3f}", f"{nm.std(ddof=1) / np.sqrt(len(nm)) if len(nm) > 1 else np.nan:.3f}"]
            count_table.append(line)
        line = [g, sum(r["true_spikes"] == 1 for r in rs), sum(r["true_spikes"] == 0 for r in rs),
                len({r["neuron"] for r in rs if r["true_spikes"] == 1})]
        for m in models:
            lo, hi = _auc_ci(rs, m)
            line += [f"{_auc(rs, m):.3f}", f"{lo:.3f}", f"{hi:.3f}"]
        d, lo, hi = _auc_diff_ci(rs)
        line += [f"{d:+.3f}", f"{lo:+.3f}", f"{hi:+.3f}"]
        auc_table.append(line)

    # Save count and AUC summary tables to CSV
    suffix = "" if noise == "all" else f"_noise{noise}"
    write_csv(path(tables, f"spike_counts{suffix}.csv"),
              ["group", "true_spikes", "windows", "neurons", "ground_truth_mean"] +
              [f"{m}_{s}" for m in models for s in ("mean", "median", "neuron_mean", "neuron_sem")], count_table)
    write_csv(path(tables, f"single_spike_auc{suffix}.csv"),
              ["group", "windows_1_spike", "windows_0_spikes", "neurons_with_1_spike"] +
              [f"{m}_{s}" for m in models for s in ("auc", "ci_low", "ci_high")] +
              ["diff_transformer_minus_cascade", "diff_ci_low", "diff_ci_high"], auc_table)

    # Plot predicted vs true counts by family (panels 1-2) and single-spike AUC (panel 3)
    fams = ["GCaMP6", "GCaMP8"]
    counts_x = np.arange(max_count + 1)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.15]})
        for ax, fam in zip(axes[:2], fams):          
            rs = groups[fam]
            for i, m in enumerate(models):
                data = [_col(m, [r for r in rs if r["true_spikes"] == n]) for n in counts_x]
                pos = counts_x + (i - 0.5) * 0.32
                bp = ax.boxplot([d if len(d) else [np.nan] for d in data], positions=pos, widths=0.26,
                                showfliers=False, patch_artist=True, manage_ticks=False,
                                medianprops=dict(color="black", lw=0.8), whiskerprops=dict(lw=0.6),
                                capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
                for b in bp["boxes"]:
                    b.set(facecolor=COLORS[m], alpha=0.85)
                means = [_neuron_means(rs, m, n).mean() if len(d) else np.nan for n, d in zip(counts_x, data)]
                ax.plot(pos, means, "D", color="black", ms=2.5, zorder=5)
            ax.plot(counts_x, counts_x, ls="--", color="#888888", lw=0.8, zorder=0)
            ax.set_xticks(counts_x, [str(n) for n in counts_x])
            ax.set_xlim(-0.6, max_count + 0.6)
            ax.set_xlabel("true spikes in the window")
            ax.set_title(f"{fam} ({len({r['neuron'] for r in rs})} neurons)", fontsize=7)
        axes[0].set_ylabel("predicted spike count")

        # Panel 3: single-spike detection AUC per indicator with shared figure legend
        ax = axes[2]                                 
        inds = [g for g in groups if g.startswith("GCaMP") and len(g) > 6]
        x = np.arange(len(inds))
        for i, m in enumerate(models):
            a = np.array([_auc(groups[g], m) for g in inds])
            bounds = np.array([_auc_ci(groups[g], m) for g in inds])
            ax.bar(x + (i - 0.5) * 0.36, a, 0.34, color=COLORS[m], label=models[m],
                   yerr=[a - bounds[:, 0], bounds[:, 1] - a], error_kw=dict(elinewidth=0.6, capsize=1.5, ecolor="#444444"))
        ax.axhline(0.5, color="#888888", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([g.replace("GCaMP", "") for g in inds])
        ax.set_ylim(0.4, 1.0)
        ax.set_ylabel("AUC, 1 spike vs none")
        ax.set_xlabel("GCaMP indicator")
        ax.set_title("single-spike detection", fontsize=7)
        handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[m]) for m in models] + \
                  [Line2D([], [], ls="--", color="#888888"), Line2D([], [], marker="D", color="black", ls="none", ms=2.5)]
        fig.legend(handles, list(models.values()) + ["perfect count", "mean over neurons"], frameon=False, ncol=4,
                   fontsize=6, loc="upper center")
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        save_figure(fig, path(out))
    print("saved", out)

    # Print count calibration and AUC summaries 
    for g in ["All"] + fams:                       
        rs = groups[g]
        print(f"\n{g}: mean predicted count by true count (mean over neurons; ideal = ground truth sum)")
        for n in counts_x:
            sub = [r for r in rs if r["true_spikes"] == n]
            if sub:
                print(f"  {n} spikes ({len(sub)} windows): ground truth {np.mean(_col('ground_truth', sub)):.2f}  " +
                      "  ".join(f"{models[m]} {_neuron_means(rs, m, n).mean():.2f}" for m in models))
    print("\nAUC 1 spike vs none (95% CI over neurons):")
    for line in auc_table:
        print(f"  {line[0]:8s} {line[1]:5d} single-spike windows: " +
              "  ".join(f"{models[m]} {line[4 + 3 * i]} [{line[5 + 3 * i]}, {line[6 + 3 * i]}]"
                        for i, m in enumerate(models)) +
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
        # One box per model and true count, side by side
        for i, m in enumerate(SPIKE_MODELS):
            data = [_col(m, [r for r in rows if r["true_spikes"] == n]) for n in counts_x]
            pos = counts_x + (i - 0.5) * 0.32
            bp = ax.boxplot(data, positions=pos, widths=0.26, showfliers=False, patch_artist=True,
                            manage_ticks=False, whis=(10, 90), medianprops=dict(color="black", lw=0.8),
                            whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6), boxprops=dict(lw=0.6))
            for box in bp["boxes"]:
                box.set(facecolor=COLORS[m], alpha=0.85)
            ax.plot(pos, [_neuron_means(rows, m, n).mean() for n in counts_x], "D", color="black", ms=2.5, zorder=5)
        ax.plot(counts_x, counts_x, ls="--", color="#888888", lw=0.8, zorder=0)
        ax.set_xticks(counts_x, [str(n) for n in counts_x])
        ax.set_xlim(-0.6, max_count + 0.6)
        ax.set_xlabel("true spikes in a 1 s window")
        ax.set_ylabel("predicted spike count")
        handles = [plt.Rectangle((0, 0), 1, 1, fc=COLORS[m]) for m in SPIKE_MODELS] + \
                  [Line2D([], [], ls="--", color="#888888"), Line2D([], [], marker="D", color="black", ls="none", ms=2.5)]
        ax.legend(handles, list(SPIKE_MODELS.values()) + ["perfect count", "mean over neurons"], frameon=False,
                  fontsize=6, loc="upper left")
        fig.tight_layout()
        save_figure(fig, path(out))
    print("saved", out)
    return fig

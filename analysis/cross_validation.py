"""4-fold cross-validation analyses comparing raw-window ridge, CASCADE, and Transformer on identical test frames:
summary tables, Figure 1 (gain over CASCADE), Figure 2 (example traces), and noise-level breakdown.
"""
import csv, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import BROKEN, EDGE, FS, INDICATOR, load_fold_with_spikes, neuron_scores
from .utils import COLORS, FIGURES, FOLDS, GRAY, PREDICTIONS, RUN, STYLE, SUMMARY, fmt, path, save_figure, write_csv

MODELS = ["Ridge (raw windows)", "CASCADE", "Transformer"]
NOISE_MODELS = ["CASCADE", "Transformer"]     # the noise-range table compares the transformer with CASCADE only
FAMILIES = {"All": None, "GCaMP6": "GCaMP6", "GCaMP8": "GCaMP8"}
AUGMENTED_MAX = 11.33   # highest noise token after augmentation (gain 1.6, sigma 0.05 on level 7)
NOISE_RANGES = {"below 2 (cleaner than training)": lambda n: n < 2,
                "2-7 (training range)": lambda n: (n >= 2) & (n <= 7),
                "7-11.3 (above training, inside augmentation)": lambda n: (n > 7) & (n <= AUGMENTED_MAX),
                "above 11.3 (beyond augmentation)": lambda n: (n > AUGMENTED_MAX) & (n <= BROKEN)}


def load_fold(k, run=RUN, drop_broken=True):
    """Load frame-level predictions, targets, and metadata for fold 'k' across all three models.
    With 'drop_broken' (default), frames of broken trials (noise level above 'BROKEN') are removed,
    so every correlation and MSE is computed on the same valid frames.
    """
    main = np.load(path(PREDICTIONS, f"fold{k}_seed0_{run}.npz"))
    neuron, target = main["neuron"], main["target"]
    preds = {"CASCADE": main["cascade"], "Transformer": main["transformer"]}
    for model, file, key in [("Ridge (raw windows)", f"ridge_raw_fold{k}_seed0.npz", "ridge")]:
        with np.load(path(PREDICTIONS, file)) as data:
            if not np.array_equal(data["neuron"], neuron) or not np.allclose(data["target"], target, atol=1e-5):
                raise ValueError(f"fold {k}: {model} and transformer predictions are not on the same frames")
            preds[model] = data[key]
    dataset, trial, noise = main["dataset"], main["trial"], main["noise_level"]
    if drop_broken:
        good = noise <= BROKEN
        neuron, dataset, target, trial, noise = neuron[good], dataset[good], target[good], trial[good], noise[good]
        preds = {m: p[good] for m, p in preds.items()}
    return neuron, dataset, target, preds, trial, noise


def in_group(neuron_name, group):
    """Check whether 'neuron_name' matches 'group' (None, family, indicator, or dataset ID)."""
    ds = neuron_name[:4]
    return group is None or ds == group or INDICATOR[ds] == group or INDICATOR[ds].startswith(group)


def mean_over(scores, group):
    """Return the mean score and neuron count for all neurons in 'group'."""
    vals = [s for n, s in scores.items() if in_group(n, group)]
    return float(np.nanmean(vals)), len(vals)


def cv_tables(run=RUN, out=SUMMARY):
    """Compute and save all 4-fold cross-validation CSV tables for raw-window ridge, CASCADE, and Transformer.
    Broken trials (noise level above 'BROKEN') are excluded from every correlation and MSE (see 'load_fold').
    Writes:
      cv_summary.csv         fold mean/std, paired diff vs CASCADE, pooled correlation, and MSE
      cv_by_indicator.csv    per-indicator pooled scores (Table II) and paired diffs (Figure 1)
      scores_by_family.csv   per-fold scores for All, GCaMP6, and GCaMP8
      scores_by_dataset.csv  per-fold scores and MSE for each dataset
      cv_by_noise.csv        scores split by trial noise range (below 2, 2-7, 7-11.3, above 11.3)
    """
    # Collect per-fold neuron correlations, MSE, noise-range scores, and per-fold table rows
    corr = {}          # per-neuron correlations by fold and model
    mse = {}           # overall MSE by fold and model
    by_family, by_dataset = [], []
    noise_corr, noise_trials = {}, {}   # per-neuron scores and trial counts by noise range
    for k in FOLDS:
        neuron, dataset, target, preds, trial, noise = load_fold(k, run)
        for name, rule in NOISE_RANGES.items():
            frames = rule(noise)
            noise_trials[k, name] = len(np.unique(trial[frames]))
            for model in NOISE_MODELS:     # per neuron, over its trials in this noise range only
                noise_corr[k, model, name] = neuron_scores(neuron, target, preds[model], frames)
        for model in MODELS:
            p = preds[model]
            corr[k, model] = neuron_scores(neuron, target, p)
            mse[k, model] = float(np.mean((p - target) ** 2))
            for name, fam in FAMILIES.items():
                c, n = mean_over(corr[k, model], fam)
                by_family.append([f"fold{k}", model, name, n, fmt(c), fmt(mse[k, model]) if fam is None else ""])
            c, n = mean_over(corr[k, model], None)
            by_dataset.append([f"fold{k}", model, "All", "all", n, fmt(c), fmt(mse[k, model])])
            for ds in sorted(set(dataset)):
                m = dataset == ds
                c, n = mean_over(corr[k, model], ds)
                by_dataset.append([f"fold{k}", model, ds, INDICATOR[ds], n, fmt(c),
                                   fmt(float(np.mean((p[m] - target[m]) ** 2)))])
    
    # Aggregate overall and per-family metrics across folds
    summary = []
    for model in MODELS:
        for name, fam in FAMILIES.items():
            per_fold = np.array([mean_over(corr[k, model], fam)[0] for k in FOLDS])
            ref = np.array([mean_over(corr[k, "CASCADE"], fam)[0] for k in FOLDS])
            pooled = {n: s for k in FOLDS for n, s in corr[k, model].items()}
            c_pooled, n_pooled = mean_over(pooled, fam)
            diff = None if model == "CASCADE" else per_fold - ref
            mses = np.array([mse[k, model] for k in FOLDS]) if fam is None else None
            summary.append([model, name, len(FOLDS), n_pooled, fmt(per_fold.mean()), fmt(per_fold.std(ddof=1)),
                            fmt(None if diff is None else diff.mean(), signed=True),
                            fmt(None if diff is None else diff.std(ddof=1)), fmt(c_pooled),
                            fmt(None if mses is None else mses.mean()), fmt(None if mses is None else mses.std(ddof=1)),
                            fmt(None if mses is None else float(np.median(mses)))])

    # Aggregate pooled scores and paired differences per GCaMP indicator
    by_indicator = []
    for model in MODELS:
        pooled = {n: s for k in FOLDS for n, s in corr[k, model].items()}
        for ind in sorted(set(INDICATOR.values())):
            c, n = mean_over(pooled, ind)
            per_fold = np.array([mean_over(corr[k, model], ind)[0] for k in FOLDS])
            ref = np.array([mean_over(corr[k, "CASCADE"], ind)[0] for k in FOLDS])
            diff = None if model == "CASCADE" else per_fold - ref        # paired on the same test neurons (Figure 1)
            by_indicator.append([model, ind, n, fmt(c), fmt(per_fold.mean()), fmt(per_fold.std(ddof=1)),
                                 fmt(None if diff is None else diff.mean(), signed=True),
                                 fmt(None if diff is None else diff.std(ddof=1))])

    # Aggregate metrics by trial noise range
    by_noise = []
    for model in NOISE_MODELS:
        for name in NOISE_RANGES:
            per_fold = np.array([mean_over(noise_corr[k, model, name], None)[0] for k in FOLDS])
            ref = np.array([mean_over(noise_corr[k, "CASCADE", name], None)[0] for k in FOLDS])
            pooled = [s for k in FOLDS for s in noise_corr[k, model, name].values()]
            diff = None if model == "CASCADE" else per_fold - ref
            by_noise.append([model, name, sum(noise_trials[k, name] for k in FOLDS), len(pooled),
                             fmt(per_fold.mean()), fmt(per_fold.std(ddof=1)),
                             fmt(None if diff is None else diff.mean(), signed=True),
                             fmt(None if diff is None else diff.std(ddof=1)), fmt(float(np.nanmean(pooled)))])

    # Write all five summary CSV files
    out = path(out)
    tables = {
        "cv_summary.csv": (["model", "family", "folds", "neurons", "corr_mean", "corr_std", "diff_vs_cascade_mean",
                            "diff_vs_cascade_std", "corr_pooled", "mse_mean", "mse_std", "mse_median"], summary),
        "cv_by_indicator.csv": (["model", "indicator", "neurons", "corr_pooled", "corr_mean", "corr_std",
                                 "diff_vs_cascade_mean", "diff_vs_cascade_std"], by_indicator),
        "scores_by_family.csv": (["split", "model", "family", "neurons", "correlation", "mse_all"], by_family),
        "scores_by_dataset.csv": (["split", "model", "dataset", "indicator", "neurons", "correlation", "mse"],
                                  by_dataset),
        "cv_by_noise.csv": (["model", "noise_level", "trials", "neurons", "corr_mean", "corr_std",
                             "diff_vs_cascade_mean", "diff_vs_cascade_std", "corr_pooled"], by_noise),
    }
    for name, (header, rows) in tables.items():
        write_csv(os.path.join(out, name), header, rows)
        print(f"{name}: {len(rows)} rows")

    # Print compact summary table 
    print("\n" + "  ".join(f"{h:>12s}" for h in ["model", "family", "corr", "std", "diff", "MSE mean"]))
    for r in summary:
        print("  ".join(f"{str(v)[:12]:>12s}" for v in (r[0], r[1], r[4], r[5], r[6], r[9])))


# Figure 1: gain over CASCADE per indicator 

def fig_results(summary=SUMMARY, out=f"{FIGURES}/results_overview.pdf", model="Transformer"):
    """Plot mean paired correlation gain over CASCADE (with fold std error bars), overall and per indicator.
    Reads 'cv_summary.csv' and 'cv_by_indicator.csv' generated by 'cv_tables'.
    """
    # Load overall and per-indicator paired differences from summary tables
    rows = lambda f: list(csv.DictReader(open(path(summary, f))))
    overall = next(r for r in rows("cv_summary.csv") if r["model"] == model and r["family"] == "All")
    per_ind = [r for r in rows("cv_by_indicator.csv") if r["model"] == model]
    groups = ["All"] + [r["indicator"].replace("GCaMP", "") for r in per_ind]
    n = [int(overall["neurons"])] + [int(r["neurons"]) for r in per_ind]
    mean = [float(overall["diff_vs_cascade_mean"])] + [float(r["diff_vs_cascade_mean"]) for r in per_ind]
    std = [float(overall["diff_vs_cascade_std"])] + [float(r["diff_vs_cascade_std"]) for r in per_ind]

    # Plot bar chart with fold std error bars and save figure
    style = dict(STYLE, **{"font.size": 8, "axes.edgecolor": "#9c9c9c", "xtick.color": "#444444",
                           "ytick.color": "#444444", "axes.labelcolor": "#333333"})
    with plt.rc_context(style):
        x = np.arange(len(groups)) + np.array([0] + [.6] * (len(groups) - 1))      # add gap after "All"
        fig, ax = plt.subplots(figsize=(3.45, 2.2))
        ax.bar(x, mean, 0.55, yerr=std, color=COLORS["transformer"], zorder=3,
               error_kw=dict(ecolor="#555555", elinewidth=0.8, capsize=2))
        ax.axhline(0, color="#333333", lw=0.8, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}\n$n$={k}" for g, k in zip(groups, n)], fontsize=7)
        ax.set_xlabel("GCaMP indicator", fontsize=7)
        ax.set_ylabel("correlation gain\nover CASCADE")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
        ax.set_ylim(-0.015, 0.05)
        fig.tight_layout()
        save_figure(fig, path(out), png_dpi=220)
    print("values:", dict(zip(groups, zip(mean, std))))
    return fig


# Figure 2: traces of a test trial 

def _segment(t, c, seconds):
    """Return start and end times of the 'seconds' window with the most true spikes (or the full trial)."""
    w = int(round(seconds * FS))
    if w <= 0 or w >= len(c):
        return t[0], t[-1]
    start = int(np.argmax(np.convolve(c, np.ones(w), mode="valid")))
    return t[start], t[start + w - 1]


def _trace_figure(pred, names, counts, k, out, seconds, width):
    """Plot dF/F, ground-truth rate, true spikes, and model predictions for trial 'k' and save it."""
    # Extract trial series, spike times, and display window
    sel = np.flatnonzero(pred["trial"] == k)
    t = (np.arange(len(sel)) + EDGE) / FS
    c = counts[k]
    dff, gt, cas, tr = pred["dff"][sel], pred["target"][sel], pred["cascade"][sel], pred["transformer"][sel]
    s0, s1 = _segment(t, c, seconds)
    st = np.repeat(t, c.astype(int))

    # Render two-panel trace figure (dF/F on top, spike rates and ticks below) and save
    with plt.rc_context(STYLE):
        fig, (a0, a1) = plt.subplots(2, 1, sharex=True, figsize=(width, 1.45), gridspec_kw={"height_ratios": [1, 1.6]})
        a0.plot(t, dff, color="#555555", lw=0.8)
        a1.fill_between(t, gt, color=GRAY, lw=0)
        a1.plot(t, cas, color=COLORS["cascade"], lw=1.1)
        a1.plot(t, tr, color=COLORS["transformer"], lw=1.1)
        shown = (t >= s0) & (t <= s1)
        top = max(gt[shown].max(), cas[shown].max(), tr[shown].max(), 1e-3)
        a1.vlines(st, -0.08 * top, -0.01 * top, color="black", lw=1)
        a0.set_xlim(s0, s1)
        a0.set_ylim(dff[shown].min() - 0.05 * np.ptp(dff[shown]), dff[shown].max() + 0.05 * np.ptp(dff[shown]))
        a1.set_ylim(-0.1 * top, 1.08 * top)
        a0.set_ylabel(r"$\Delta F/F$"); a1.set_ylabel("spike rate"); a1.set_xlabel("time (s)")
        r = lambda y: np.corrcoef(y, gt)[0, 1] if gt.std() > 0 and y.std() > 0 else np.nan
        ds = names[k][:4]
        fig.text(0.01, 0.995, f"{INDICATOR.get(ds, ds)} ({ds}), trial correlation: CASCADE {r(cas):.2f}, "
                 f"transformer {r(tr):.2f}", ha="left", va="top", fontsize=7)     # same line as the legend
        fig.legend([plt.Rectangle((0, 0), 1, 1, fc=GRAY), Line2D([], [], color="black", marker="|", ls="none", ms=6),
                    Line2D([], [], color=COLORS["cascade"]), Line2D([], [], color=COLORS["transformer"])],
                   ["ground truth", "true spikes", "CASCADE", "transformer"],
                   frameon=False, ncol=4, fontsize=6, loc="upper right", borderaxespad=0.1,
                   handlelength=1.4, columnspacing=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.2)
        save_figure(fig, out, dpi=300 if out.endswith(".pdf") else 200)
    return fig


def traces(fold=None, trial=None, run=RUN, seconds=0, width=7.0, out=None):
    """Plot dF/F, ground-truth rate, true spikes, CASCADE, and Transformer predictions for test trials.
    Shows the 'seconds' window with the most true spikes (or the full trial when 'seconds' is 0).
    Saves one figure to 'out' when 'fold', 'trial', and 'out' are given, otherwise saves every
    trial with spikes under 'figures_fig2/'. Returns the last figure.
    """
    fig = None
    for f in [fold] if fold is not None else FOLDS:
        pred, names, counts = load_fold_with_spikes(f, run)
        trials = [trial] if trial is not None else range(len(names))
        for k in trials:
            if counts[k].sum() == 0:
                continue
            target = path(out) if (out and trial is not None) else \
                path("figures_fig2", f"fold{f}", f"{names[k][:4]}_trial_{k:03d}.png")
            fig = _trace_figure(pred, names, counts, k, target, seconds, width)
        print(f"fold {f}: done ({len(trials)} trials)")
    return fig


# Quality vs noise level 

def noise_levels(run=RUN, bins=(0, 2, 3, 4, 5, 7, 50), family=None, out=f"{FIGURES}/noise_levels.pdf",
                 table=f"{SUMMARY}/cv_by_noise_bins.csv"):
    """Evaluate per-neuron correlation across trial noise-level bins for CASCADE vs Transformer.
    For each fold and noise bin, computes per-neuron correlation over trials in that bin and averages
    across neurons (optionally filtered to 'GCaMP6' or 'GCaMP8' via 'family'). Saves the
    summary CSV and a two-panel figure (fold mean and std on top, paired difference on bottom, with
    the 2-7 training range shaded; the last bin edge excludes broken recordings).
    """
    # Compute per-fold neuron correlations and paired differences in each noise bin
    models = {"cascade": "CASCADE", "transformer": "Transformer"}
    edges = np.array(bins, dtype=float)
    labels = [f"<{edges[1]:g}" if i == 0 else (f">{edges[i]:g}" if i == len(edges) - 2 else
                                               f"{edges[i]:g}-{edges[i + 1]:g}") for i in range(len(edges) - 1)]
    mean = {m: np.full((len(FOLDS), len(labels)), np.nan) for m in models}     
    diff = np.full((len(FOLDS), len(labels)), np.nan)
    neurons, trials = np.zeros(len(labels), int), np.zeros(len(labels), int)
    for fi, k in enumerate(FOLDS):
        d = np.load(path(PREDICTIONS, f"fold{k}_seed0_{run}.npz"))
        neuron, target, noise, trial = d["neuron"], d["target"], d["noise_level"], d["trial"]
        keep = np.ones(len(neuron), bool) if family is None else \
            np.array([INDICATOR.get(n[:4], "")[:6] == family for n in neuron])
        for b in range(len(labels)):
            frames = keep & (noise >= edges[b]) & (noise < edges[b + 1])
            scores = {m: neuron_scores(neuron, target, d[m], frames) for m in models}
            both = [n for n in scores["cascade"] if np.isfinite(scores["cascade"][n])
                    and np.isfinite(scores["transformer"].get(n, np.nan))]
            if not both:
                continue
            for m in models:
                mean[m][fi, b] = np.mean([scores[m][n] for n in both])
            diff[fi, b] = np.mean([scores["transformer"][n] - scores["cascade"][n] for n in both])
            neurons[b] += len(both)
            trials[b] += len(np.unique(trial[frames]))

    # Aggregate statistics across folds and write the summary CSV
    rows = []
    for b, lab in enumerate(labels):
        ok = np.isfinite(diff[:, b])
        rows.append([lab, trials[b], neurons[b]] +
                    [f"{x:.4f}" for m in models for x in (np.nanmean(mean[m][:, b]), np.nanstd(mean[m][:, b], ddof=1))] +
                    [f"{np.nanmean(diff[:, b]):+.4f}", f"{np.nanstd(diff[:, b], ddof=1):.4f}",
                     f"{int((diff[ok, b] > 0).sum())}/{int(ok.sum())}"])
    write_csv(path(table), ["noise_level", "trials", "neurons", "cascade_mean", "cascade_std", "transformer_mean",
                            "transformer_std", "diff_mean", "diff_std", "folds_with_transformer_better"], rows)
    print("saved", table)

    # Plot correlation and paired difference across noise bins and save the figure
    with plt.rc_context(STYLE):
        x = np.arange(len(labels))
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.45, 3.0), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
        train = [i for i, lab in enumerate(labels) if edges[i] >= 2 and edges[i + 1] <= 7]
        for ax in (a1, a2):
            if train:
                ax.axvspan(min(train) - 0.5, max(train) + 0.5, color="#eeeeee", zorder=0, lw=0)
        for m, label in models.items():
            a1.errorbar(x, np.nanmean(mean[m], 0), yerr=np.nanstd(mean[m], 0, ddof=1), marker="o", ms=3, lw=1,
                        capsize=2, color=COLORS[m], label=label)
        a1.set_ylabel("correlation per neuron")
        a1.legend(frameon=False, fontsize=6, loc="lower left")
        a1.text(np.mean(train) if train else 0, a1.get_ylim()[1], "training range", ha="center", va="top",
                fontsize=6, color="#777777")
        a2.axhline(0, color="#333333", lw=0.7)
        a2.errorbar(x, np.nanmean(diff, 0), yerr=np.nanstd(diff, 0, ddof=1), marker="o", ms=3, lw=1, capsize=2,
                    color="#555555")
        a2.set_ylabel("transformer\n− CASCADE")
        a2.set_xticks(x)
        a2.set_xticklabels([f"{lab}\n$n$={n}" for lab, n in zip(labels, neurons)], fontsize=6)
        a2.set_xlabel("noise level of the test trial (% s$^{1/2}$)")
        fig.tight_layout(h_pad=0.4)
        save_figure(fig, path(out))
    print("saved", out)

    # Print summary table
    print("\nnoise    trials neurons  CASCADE         Transformer     difference (folds better)")
    for b, lab in enumerate(labels):
        ok = np.isfinite(diff[:, b])
        print(f"{lab:8s} {trials[b]:6d} {neurons[b]:7d}  " +
              "  ".join(f"{np.nanmean(mean[m][:, b]):.3f}±{np.nanstd(mean[m][:, b], ddof=1):.3f}" for m in models) +
              f"   {np.nanmean(diff[:, b]):+.3f}±{np.nanstd(diff[:, b], ddof=1):.3f} "
              f"({int((diff[ok, b] > 0).sum())}/{int(ok.sum())})")
    return fig

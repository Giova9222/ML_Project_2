"""All tables and figures of the report, from the saved predictions (results/predictions/). No GPU, nothing retrained.

Every analysis is a function that writes its tables (results/summary/) and its figure (report/figures/, PDF + PNG)
and returns the figure, so the notebook (results.ipynb) and the command line use the same code:

    python analysis.py all                                  # everything in the report
    python analysis.py cv                                   # CV tables (overall, per indicator, fold, dataset, noise)
    python analysis.py cv --run bag5_w16_seed0_d64_l3 --out results/summary/full_pool    # uncapped training pool
    python analysis.py fig1                                 # Figure 1: gain over CASCADE per indicator
    python analysis.py traces --fold 1 --trial 106 --out report/figures/example_trace.pdf    # Figure 2
    python analysis.py traces                               # every test trial of every fold -> figures_fig2/
    python analysis.py noise                                # quality vs noise level of the test trial
    python analysis.py spikes                               # spike counting and single-spike detection
    python analysis.py counts                               # predicted vs true spike count (from spikes' table)
    python analysis.py lodo                                 # leave one dataset out

`traces` and `spikes` also read the ground truth in data/raw/; `lodo` needs the lodo_*.npz predictions of
models/window_transformer.py --lodo DSxx.

Metric everywhere: Pearson correlation per neuron (its trials concatenated, edges already trimmed in the
predictions), averaged over neurons; neurons without spikes are skipped.
"""
import argparse, csv, glob, os, re
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, wilcoxon
from common import BROKEN, EDGE, FS, INDICATOR, ROOT, load_fold_with_spikes, neuron_scores

RUN = "bag5_cap5M_w16_seed0_d64_l3"     # reported run (training pool capped at 5M windows, as CASCADE)
FOLDS = [0, 1, 2, 3]
SUMMARY = "results/summary"
FIGURES = "report/figures"
PREDICTIONS = "results/predictions"
COLORS = {"cascade": "#257de0", "transformer": "#00b894"}
GRAY = "#d0d0d0"
STYLE = {"font.size": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False}


def path(*parts):
    """A path of the repository (absolute paths are kept), so the functions work from any folder."""
    return os.path.join(ROOT, *parts)


def write_csv(file, header, rows):
    os.makedirs(os.path.dirname(file) or ".", exist_ok=True)
    with open(file, "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)


def save_figure(fig, out, png_dpi=300, dpi=None):
    """`out` (PDF) and the same name as PNG."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=dpi) if dpi else fig.savefig(out)
    if out.endswith(".pdf"):
        fig.savefig(out[:-4] + ".png", dpi=png_dpi)
    plt.close(fig)


def fmt(x, signed=False):
    return "" if x is None else (f"{x:+.4f}" if signed else f"{x:.4f}")


# ---------------- cross-validation tables ----------------

MODELS = ["CASCADE", "MOMENT (frozen) + ridge", "Transformer"]
FAMILIES = {"All": None, "GCaMP6": "GCaMP6", "GCaMP8": "GCaMP8"}
NOISE_RANGES = {"below 2 (cleaner than training)": lambda n: n < 2,
                "2-7 (training range)": lambda n: (n >= 2) & (n <= 7),
                "above 7 (noisier than training)": lambda n: (n > 7) & (n <= BROKEN)}


def load_fold(k, run=RUN):
    """Frames of one fold: neuron, dataset, target, the prediction of every model, trial and noise level."""
    main = np.load(path(PREDICTIONS, f"fold{k}_seed0_{run}.npz"))
    moment = np.load(path(PREDICTIONS, f"moment_linear_base_fold{k}_seed0.npz"))
    assert (moment["neuron"] == main["neuron"]).all() and np.allclose(moment["target"], main["target"], atol=1e-5), \
        f"fold {k}: MOMENT and transformer predictions are not on the same frames"
    preds = {"CASCADE": main["cascade"], "MOMENT (frozen) + ridge": moment["moment"],
             "Transformer": main["transformer"]}
    return main["neuron"], main["dataset"], main["target"], preds, main["trial"], main["noise_level"]


def in_group(neuron_name, group):
    """group: None (all), a family ('GCaMP6'), an indicator ('GCaMP8f') or a dataset ('DS09')."""
    ds = neuron_name[:4]
    return group is None or ds == group or INDICATOR[ds] == group or INDICATOR[ds].startswith(group)


def mean_over(scores, group):
    vals = [s for n, s in scores.items() if in_group(n, group)]
    return float(np.nanmean(vals)), len(vals)


def cv_tables(run=RUN, out=SUMMARY):
    """Tables of the 4-fold cross-validation (transformer, CASCADE and MOMENT on the same frames):

      cv_summary.csv         mean +- std over folds, paired difference to CASCADE, pooled score, MSE
      cv_by_indicator.csv    per indicator: pooled (Table II) and paired difference over folds (Figure 1)
      scores_by_family.csv   per fold: All / GCaMP6 / GCaMP8
      scores_by_dataset.csv  per fold and per dataset
      cv_by_noise.csv        by noise level of the test trial: below, inside and above the training range 2-7
    """
    corr = {}          # (fold, model) -> {neuron: correlation}
    mse = {}           # (fold, model) -> MSE over all frames
    by_family, by_dataset = [], []
    noise_corr, noise_trials = {}, {}   # (fold, model, range) -> {neuron: correlation}; (fold, range) -> trials
    for k in FOLDS:
        neuron, dataset, target, preds, trial, noise = load_fold(k, run)
        for name, rule in NOISE_RANGES.items():
            frames = rule(noise)
            noise_trials[k, name] = len(np.unique(trial[frames]))
            for model in MODELS:     # per neuron, over its trials in this noise range only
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

    by_indicator = []
    for model in MODELS:
        pooled = {n: s for k in FOLDS for n, s in corr[k, model].items()}
        for ind in sorted(set(INDICATOR.values())):
            c, n = mean_over(pooled, ind)
            per_fold = np.array([mean_over(corr[k, model], ind)[0] for k in FOLDS])
            ref = np.array([mean_over(corr[k, "CASCADE"], ind)[0] for k in FOLDS])
            diff = None if model == "CASCADE" else per_fold - ref        # paired, same test neurons (Figure 1)
            by_indicator.append([model, ind, n, fmt(c), fmt(per_fold.mean()), fmt(per_fold.std(ddof=1)),
                                 fmt(None if diff is None else diff.mean(), signed=True),
                                 fmt(None if diff is None else diff.std(ddof=1))])

    by_noise = []
    for model in MODELS:
        for name in NOISE_RANGES:
            per_fold = np.array([mean_over(noise_corr[k, model, name], None)[0] for k in FOLDS])
            ref = np.array([mean_over(noise_corr[k, "CASCADE", name], None)[0] for k in FOLDS])
            pooled = [s for k in FOLDS for s in noise_corr[k, model, name].values()]
            diff = None if model == "CASCADE" else per_fold - ref
            by_noise.append([model, name, sum(noise_trials[k, name] for k in FOLDS), len(pooled),
                             fmt(per_fold.mean()), fmt(per_fold.std(ddof=1)),
                             fmt(None if diff is None else diff.mean(), signed=True),
                             fmt(None if diff is None else diff.std(ddof=1)), fmt(float(np.nanmean(pooled)))])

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

    print("\n" + "  ".join(f"{h:>12s}" for h in ["model", "family", "corr", "std", "diff", "MSE median"]))
    for r in summary:
        print("  ".join(f"{str(v)[:12]:>12s}" for v in (r[0], r[1], r[4], r[5], r[6], r[11])))


# ---------------- Figure 1: gain over CASCADE per indicator ----------------

def fig_results(summary=SUMMARY, out=f"{FIGURES}/results_overview.pdf", model="Transformer"):
    """Bars = mean over folds of the paired difference to CASCADE (same test neurons), error bars = std over
    folds, overall and per indicator. From cv_summary.csv and cv_by_indicator.csv (cv_tables)."""
    rows = lambda f: list(csv.DictReader(open(path(summary, f))))
    overall = next(r for r in rows("cv_summary.csv") if r["model"] == model and r["family"] == "All")
    per_ind = [r for r in rows("cv_by_indicator.csv") if r["model"] == model]
    groups = ["All"] + [r["indicator"].replace("GCaMP", "") for r in per_ind]
    n = [int(overall["neurons"])] + [int(r["neurons"]) for r in per_ind]
    mean = [float(overall["diff_vs_cascade_mean"])] + [float(r["diff_vs_cascade_mean"]) for r in per_ind]
    std = [float(overall["diff_vs_cascade_std"])] + [float(r["diff_vs_cascade_std"]) for r in per_ind]

    style = dict(STYLE, **{"font.size": 8, "axes.edgecolor": "#9c9c9c", "xtick.color": "#444444",
                           "ytick.color": "#444444", "axes.labelcolor": "#333333"})
    with plt.rc_context(style):
        x = np.arange(len(groups)) + np.array([0] + [.6] * (len(groups) - 1))      # gap after "All"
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


# ---------------- Figure 2: traces of a test trial ----------------

def _segment(t, c, seconds):
    """Start and end time of the segment shown: the `seconds` window with the most true spikes."""
    w = int(round(seconds * FS))
    if w <= 0 or w >= len(c):
        return t[0], t[-1]
    start = int(np.argmax(np.convolve(c, np.ones(w), mode="valid")))
    return t[start], t[start + w - 1]


def _trace_figure(pred, names, counts, k, out, seconds, width):
    sel = np.flatnonzero(pred["trial"] == k)
    t = (np.arange(len(sel)) + EDGE) / FS
    c = counts[k]
    dff, gt, cas, tr = pred["dff"][sel], pred["target"][sel], pred["cascade"][sel], pred["transformer"][sel]
    s0, s1 = _segment(t, c, seconds)
    st = np.repeat(t, c.astype(int))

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
    """dF/F, ground-truth rate, true spikes, CASCADE and transformer over one test trial (the `seconds` window with
    the most true spikes, the whole trial with 0). With fold and trial and `out`: one figure (Figure 2 of the
    report); otherwise every trial with spikes of the chosen folds -> figures_fig2/fold<k>/<dataset>_trial_<k>.png.
    Returns the last figure."""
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


# ---------------- quality vs noise level ----------------

def noise_levels(run=RUN, bins=(0, 2, 3, 4, 5, 7, 50), family=None, out=f"{FIGURES}/noise_levels.pdf",
                 table=f"{SUMMARY}/cv_by_noise_bins.csv"):
    """Correlation per neuron vs the noise level of the test trial (CASCADE's measure), CASCADE vs transformer.
    In each bin and fold the correlation is computed per neuron on its trials in that bin, then averaged over
    neurons. Top: mean +- std over folds. Bottom: paired difference transformer - CASCADE. Gray band: training
    range (levels 2-7). The last bin edge excludes broken recordings. family: only 'GCaMP6' or 'GCaMP8' neurons."""
    models = {"cascade": "CASCADE", "transformer": "Transformer"}
    edges = np.array(bins, dtype=float)
    labels = [f"<{edges[1]:g}" if i == 0 else (f">{edges[i]:g}" if i == len(edges) - 2 else
                                               f"{edges[i]:g}-{edges[i + 1]:g}") for i in range(len(edges) - 1)]
    mean = {m: np.full((len(FOLDS), len(labels)), np.nan) for m in models}     # fold x bin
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

    print("\nnoise    trials neurons  CASCADE         Transformer     difference (folds better)")
    for b, lab in enumerate(labels):
        ok = np.isfinite(diff[:, b])
        print(f"{lab:8s} {trials[b]:6d} {neurons[b]:7d}  " +
              "  ".join(f"{np.nanmean(mean[m][:, b]):.3f}±{np.nanstd(mean[m][:, b], ddof=1):.3f}" for m in models) +
              f"   {np.nanmean(diff[:, b]):+.3f}±{np.nanstd(diff[:, b], ddof=1):.3f} "
              f"({int((diff[ok, b] > 0).sum())}/{int(ok.sum())})")
    return fig


# ---------------- spike counting and single-spike detection ----------------

SPIKE_MODELS = {"cascade": "CASCADE", "transformer": "Transformer"}
_col = lambda key, rs: np.array([r[key] for r in rs])


def _by_neuron(rs):
    by = {}
    for r in rs:
        by.setdefault(r["neuron"], []).append(r)
    return by


def _neuron_means(rs, model, n):
    """Mean predicted count per neuron for windows with n true spikes (each neuron weighs the same)."""
    by = {}
    for r in rs:
        if r["true_spikes"] == n:
            by.setdefault(r["neuron"], []).append(r[model])
    return np.array([np.mean(v) for v in by.values()])


def _auc(rs, model):
    one = _col(model, [r for r in rs if r["true_spikes"] == 1])
    zero = _col(model, [r for r in rs if r["true_spikes"] == 0])
    if not len(one) or not len(zero):
        return np.nan
    return mannwhitneyu(one, zero).statistic / (len(one) * len(zero))


def _auc_ci(rs, model, n_boot=500, seed=0):
    """95% CI of the AUC, resampling neurons (windows of the same neuron are not independent)."""
    rng = np.random.default_rng(seed)
    by = _by_neuron(rs)
    neurons = list(by)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(neurons), len(neurons))
        vals.append(_auc([r for i in pick for r in by[neurons[i]]], model))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    return (np.quantile(vals, 0.025), np.quantile(vals, 0.975)) if len(vals) else (np.nan, np.nan)


def _auc_diff_ci(rs, n_boot=500, seed=0):
    """Transformer - CASCADE AUC with a 95% CI, both models on the same resampled neurons (paired)."""
    rng = np.random.default_rng(seed)
    by = _by_neuron(rs)
    neurons = list(by)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(neurons), len(neurons))
        sample = [r for i in pick for r in by[neurons[i]]]
        vals.append(_auc(sample, "transformer") - _auc(sample, "cascade"))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    d = _auc(rs, "transformer") - _auc(rs, "cascade")
    return (d,) + ((np.quantile(vals, 0.025), np.quantile(vals, 0.975)) if len(vals) else (np.nan, np.nan))


def spike_windows(run=RUN, win=1.0, guard=0.4, max_count=3, noise="all"):
    """Test trials cut into consecutive windows of `win` s. A window is kept if it has 0..max_count true spikes and
    none in the `guard` s before and after it, so the smoothed rate of spikes outside the window does not leak in.
    Predicted count of a model = its rate summed over the window plus both guard bands (the Gaussian, sigma 0.2 s,
    spreads one spike over about +-0.4 s); the same sum of the ground-truth rate is the ideal value.
    noise: 'all' or a range of the trial noise level, e.g. '2-7'."""
    W, G = int(round(win * FS)), int(round(guard * FS))

    def noise_ok(level):
        if level > BROKEN:
            return False
        if noise == "all":
            return True
        lo, hi = (float(x) for x in noise.split("-"))
        return lo <= level <= hi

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
            for a in range(G, len(c) - W - G + 1, W):                  # consecutive windows, guard inside the trial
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
    """Predicted vs true spike count in windows with exactly 0..3 true spikes (see spike_windows), per model and
    indicator family, and single-spike detection: AUC = probability that a window with one isolated spike gets a
    higher predicted count than a window with none, per indicator, with a 95% bootstrap CI over neurons.
    Writes spike_counts.csv and single_spike_auc.csv (with a _noise<range> suffix if noise != 'all')."""
    rows = spike_windows(run, win, guard, max_count, noise)
    models = SPIKE_MODELS
    groups = {"All": rows, "GCaMP6": [r for r in rows if r["family"] == "GCaMP6"],
              "GCaMP8": [r for r in rows if r["family"] == "GCaMP8"]}
    for ind in sorted(set(r["indicator"] for r in rows)):
        groups[ind] = [r for r in rows if r["indicator"] == ind]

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

    suffix = "" if noise == "all" else f"_noise{noise}"
    write_csv(path(tables, f"spike_counts{suffix}.csv"),
              ["group", "true_spikes", "windows", "neurons", "ground_truth_mean"] +
              [f"{m}_{s}" for m in models for s in ("mean", "median", "neuron_mean", "neuron_sem")], count_table)
    write_csv(path(tables, f"single_spike_auc{suffix}.csv"),
              ["group", "windows_1_spike", "windows_0_spikes", "neurons_with_1_spike"] +
              [f"{m}_{s}" for m in models for s in ("auc", "ci_low", "ci_high")] +
              ["diff_transformer_minus_cascade", "diff_ci_low", "diff_ci_high"], auc_table)

    fams = ["GCaMP6", "GCaMP8"]
    counts_x = np.arange(max_count + 1)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.15]})
        for ax, fam in zip(axes[:2], fams):          # predicted vs true count, box per model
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

        ax = axes[2]                                 # AUC 1 vs 0 spikes per indicator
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

    for g in ["All"] + fams:                         # numbers for the text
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


def spike_count_calibration(tables=SUMMARY, out=f"{FIGURES}/spike_count_calibration.pdf"):
    """Figure of the report: predicted vs true spike count in 1 s windows, all test neurons pooled (group 'All' of
    spike_counts.csv, written by spike_counts). Points = mean over neurons, error bars = SEM over neurons."""
    with open(path(tables, "spike_counts.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == "All"]
    counts = [int(r["true_spikes"]) for r in rows]
    top = 4.7
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(2.2, 2.5))
        ax.plot([0, 3.3], [0, 3.3], "--", color="#888888", lw=0.9, label="ideal")
        for m in SPIKE_MODELS:
            y = [float(r[f"{m}_neuron_mean"]) for r in rows]
            e = [float(r[f"{m}_neuron_sem"]) for r in rows]
            ax.errorbar(counts, y, yerr=e, color=COLORS[m], marker="o", ms=3, lw=1.3, capsize=1.5,
                        label=SPIKE_MODELS[m])
        ax.set_xlim(-0.2, 3.3); ax.set_ylim(-0.2, top)
        ax.set_aspect("equal")                       # same scale on both axes: the ideal line is the diagonal
        ax.set_xticks(counts); ax.set_yticks(range(int(top) + 1))
        ax.set_xlabel("true spikes in a 1 s window"); ax.set_ylabel("predicted spike count")
        ax.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.5)
        fig.tight_layout()
        save_figure(fig, path(out))
    print("saved", out)
    return fig


# ---------------- leave one dataset out ----------------

def lodo(run=RUN, out=f"{SUMMARY}/lodo_by_dataset.csv", fig_out=f"{FIGURES}/lodo.pdf"):
    """Generalisation to a dataset (laboratory, preparation) never seen in training: both models retrained without
    it (models/window_transformer.py --lodo DSxx). Per held-out dataset: correlation per neuron of both models, paired
    difference, neurons where the transformer is better, Wilcoxon p; broken trials excluded. Figure: paired
    difference per held-out dataset (one dot per neuron, bar = mean)."""
    files = sorted(glob.glob(path(PREDICTIONS, f"lodo_*_seed0_{run}.npz")))
    if not files:
        raise SystemExit(f"no results/predictions/lodo_*_seed0_{run}.npz: run models/window_transformer.py --lodo DSxx first")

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

    all_diff = np.concatenate(list(per_neuron.values()))
    rows.append(["All", "", len(all_diff), "", "", f"{all_diff.mean():+.4f}",
                 f"{int((all_diff > 0).sum())}/{len(all_diff)}",
                 f"{wilcoxon(all_diff).pvalue:.3g}" if len(all_diff) > 1 else ""])
    write_csv(path(out), ["held_out", "indicator", "neurons", "cascade", "transformer", "difference",
                          "transformer_better", "wilcoxon_p"], rows)
    for r in rows:
        print("  ".join(str(v) for v in r))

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
        ax.set_ylabel("transformer − CASCADE\n(correlation per neuron)")
        ax.set_xlabel("held-out dataset (never seen in training)")
        fig.tight_layout()
        save_figure(fig, path(fig_out))
    print("saved", out, "and", fig_out)
    return fig


# ---------------- everything in the report ----------------

def all_results():
    """Every table and figure of the report, in order (Figure 1 reads the tables of cv_tables)."""
    cv_tables()
    cv_tables(run="bag5_w16_seed0_d64_l3", out=f"{SUMMARY}/full_pool")     # uncapped training pool
    fig_results()
    traces(fold=1, trial=106, out=f"{FIGURES}/example_trace.pdf")
    noise_levels()
    spike_counts()
    spike_count_calibration()
    lodo()


# ---------------- notebook helpers ----------------

def read_table(name, index=None):
    """A summary table as written above (numbers kept exactly as formatted there), as a DataFrame."""
    import pandas as pd
    df = pd.read_csv(path(SUMMARY, name), dtype=str, keep_default_na=False)
    return df.set_index(index) if index else df


def pm(mean, std):
    """'mean ± std' from two string columns (empty if the mean is missing)."""
    return [f"{m} ± {s}" if m else "" for m, s in zip(mean, std)]


def ci(value, low, high):
    """'value [low, high]' from three string columns."""
    return [f"{v} [{lo}, {hi}]" for v, lo, hi in zip(value, low, high)]


def show_figure(name, width=700):
    """Show report/figures/<name>.png in the notebook."""
    from IPython.display import Image, display
    display(Image(path(FIGURES, name + ".png"), width=width))


# ---------------- command line ----------------

def main():
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("all", help="every table and figure of the report")
    p = sub.add_parser("cv", help="cross-validation tables")
    p.add_argument("--run", default=RUN, help="transformer run tag without the foldK_seed0_ prefix")
    p.add_argument("--out", default=SUMMARY, help="folder for the CSV tables")
    sub.add_parser("fig1", help="Figure 1: gain over CASCADE per indicator")
    p = sub.add_parser("traces", help="Figure 2: traces of test trials")
    p.add_argument("--run", default=RUN)
    p.add_argument("--fold", type=int, default=None, help="only this fold (default: all four)")
    p.add_argument("--trial", type=int, default=None, help="only this trial (the number in the file names)")
    p.add_argument("--seconds", type=float, default=0,
                   help="length of the segment shown (the densest one); the whole trial if 0 or shorter")
    p.add_argument("--width", type=float, default=7.0, help="figure width in inches (7 = IEEE text width)")
    p.add_argument("--out", default=None, help="output file for a single --fold/--trial figure")
    p = sub.add_parser("noise", help="quality vs noise level")
    p.add_argument("--run", default=RUN)
    p.add_argument("--bins", type=float, nargs="+", default=[0, 2, 3, 4, 5, 7, 50], help="edges of the noise bins")
    p.add_argument("--family", default=None, help="only GCaMP6 or GCaMP8 neurons")
    p.add_argument("--out", default=f"{FIGURES}/noise_levels.pdf")
    p.add_argument("--table", default=f"{SUMMARY}/cv_by_noise_bins.csv")
    p = sub.add_parser("spikes", help="spike counting and single-spike detection")
    p.add_argument("--run", default=RUN)
    p.add_argument("--win", type=float, default=1.0, help="window length (s)")
    p.add_argument("--guard", type=float, default=0.4, help="spike-free margin before and after the window (s)")
    p.add_argument("--max_count", type=int, default=3)
    p.add_argument("--noise", default="all", help="'all' or a range of the trial noise level, e.g. '2-7'")
    p.add_argument("--out", default=f"{FIGURES}/spike_counts.pdf")
    p.add_argument("--tables", default=SUMMARY)
    p = sub.add_parser("counts", help="predicted vs true spike count, all neurons (figure of the report)")
    p.add_argument("--tables", default=SUMMARY, help="folder with spike_counts.csv (from the spikes command)")
    p.add_argument("--out", default=f"{FIGURES}/spike_count_calibration.pdf")
    p = sub.add_parser("lodo", help="leave one dataset out")
    p.add_argument("--run", default=RUN)
    p.add_argument("--out", default=f"{SUMMARY}/lodo_by_dataset.csv")
    p.add_argument("--fig", default=f"{FIGURES}/lodo.pdf")
    a = parser.parse_args()

    if a.cmd == "all":
        all_results()
    elif a.cmd == "cv":
        cv_tables(a.run, a.out)
    elif a.cmd == "fig1":
        fig_results()
    elif a.cmd == "traces":
        traces(a.fold, a.trial, a.run, a.seconds, a.width, a.out)
    elif a.cmd == "noise":
        noise_levels(a.run, a.bins, a.family, a.out, a.table)
    elif a.cmd == "spikes":
        spike_counts(a.run, a.win, a.guard, a.max_count, a.noise, a.out, a.tables)
    elif a.cmd == "counts":
        spike_count_calibration(a.tables, a.out)
    elif a.cmd == "lodo":
        lodo(a.run, a.out, a.fig)


if __name__ == "__main__":
    main()

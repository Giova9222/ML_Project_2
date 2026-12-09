"""Result tables of the 4-fold cross-validation, computed directly from the saved predictions.

Reads results/predictions/fold<k>_seed0_<RUN>.npz (transformer and CASCADE on the same frames) and
results/predictions/moment_linear_base_fold<k>_seed0.npz (MOMENT on the same frames), and writes:

  results/summary/cv_summary.csv        mean +- std over folds, paired difference to CASCADE, pooled score, MSE
  results/summary/cv_by_indicator.csv   per indicator: pooled (Table II) and paired difference over folds (Fig. 1)
  results/summary/scores_by_family.csv  per fold: All / GCaMP6 / GCaMP8
  results/summary/scores_by_dataset.csv per fold and per dataset
  results/summary/cv_by_noise.csv       by noise level of the test trial: below, inside and above the training
                                        range 2-7 (noise levels the models never saw in training)

Metric: Pearson correlation per neuron (its trials concatenated, edges already trimmed in the files), averaged
over neurons; neurons without spikes are skipped. MSE on the rate, over all frames.

    python make_tables.py                                                   # main run (5M cap, as CASCADE)
    python make_tables.py --run bag5_w16_seed0_d64_l3 --out results/summary/full_pool   # uncapped pool
"""
import argparse, csv, os
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="bag5_cap5M_w16_seed0_d64_l3",
                    help="transformer run tag without the foldK_seed0_ prefix (default: the reported run)")
parser.add_argument("--out", default="results/summary", help="folder for the CSV tables")
args = parser.parse_args()
RUN, OUT = args.run, args.out
FOLDS = [0, 1, 2, 3]
INDICATOR = {"DS09": "GCaMP6f", "DS10": "GCaMP6f", "DS11": "GCaMP6f", "DS12": "GCaMP6s", "DS13": "GCaMP6s",
             "DS14": "GCaMP6s", "DS15": "GCaMP6s", "DS16": "GCaMP6s", "DS30": "GCaMP8f", "DS31": "GCaMP8m",
             "DS32": "GCaMP8s"}
FAMILIES = {"All": None, "GCaMP6": "GCaMP6", "GCaMP8": "GCaMP8"}
MODELS = ["CASCADE", "MOMENT (frozen) + ridge", "Transformer"]
BROKEN = 50                  # trials with a noise level above this are broken recordings (3 trials: 102, 110, 479)
NOISE_RANGES = {"below 2 (cleaner than training)": lambda n: n < 2,
                "2-7 (training range)": lambda n: (n >= 2) & (n <= 7),
                "above 7 (noisier than training)": lambda n: (n > 7) & (n <= BROKEN)}


def load_fold(k):
    """Frames of one fold: neuron, dataset, target and the prediction of every model."""
    main = np.load(f"results/predictions/fold{k}_seed0_{RUN}.npz")
    moment = np.load(f"results/predictions/moment_linear_base_fold{k}_seed0.npz")
    assert (moment["neuron"] == main["neuron"]).all() and np.allclose(moment["target"], main["target"], atol=1e-5), \
        f"fold {k}: MOMENT and transformer predictions are not on the same frames"
    preds = {"CASCADE": main["cascade"], "MOMENT (frozen) + ridge": moment["moment"],
             "Transformer": main["transformer"]}
    return main["neuron"], main["dataset"], main["target"], preds, main["trial"], main["noise_level"]


def neuron_scores(neuron, target, pred, frames=None):
    """{neuron: correlation} for every neuron with at least one spike (only `frames`, if given)."""
    scores = {}
    frames = np.ones(len(neuron), bool) if frames is None else frames
    for n in np.unique(neuron[frames]):
        m = frames & (neuron == n)
        if target[m].std() > 0:
            scores[n] = np.corrcoef(pred[m], target[m])[0, 1] if pred[m].std() > 0 else np.nan
    return scores


def in_group(neuron_name, group):
    """group: None (all), a family ('GCaMP6'), an indicator ('GCaMP8f') or a dataset ('DS09')."""
    ds = neuron_name[:4]
    return group is None or ds == group or INDICATOR[ds] == group or INDICATOR[ds].startswith(group)


def mean_over(scores, group):
    vals = [s for n, s in scores.items() if in_group(n, group)]
    return float(np.nanmean(vals)), len(vals)


def fmt(x, signed=False):
    return "" if x is None else (f"{x:+.4f}" if signed else f"{x:.4f}")


# ---------------- per fold ----------------

corr = {}          # (fold, model) -> {neuron: correlation}
mse = {}           # (fold, model, group) -> MSE over the frames of that group
by_family, by_dataset = [], []
noise_corr, noise_trials = {}, {}   # (fold, model, range) -> {neuron: correlation}; (fold, range) -> trials
for k in FOLDS:
    neuron, dataset, target, preds, trial, noise = load_fold(k)
    for name, rule in NOISE_RANGES.items():
        frames = rule(noise)
        noise_trials[k, name] = len(np.unique(trial[frames]))
        for model in MODELS:     # per neuron, over its trials in this noise range only
            noise_corr[k, model, name] = neuron_scores(neuron, target, preds[model], frames)
    for model in MODELS:
        p = preds[model]
        corr[k, model] = neuron_scores(neuron, target, p)
        mse[k, model, None] = float(np.mean((p - target) ** 2))
        for name, fam in FAMILIES.items():
            c, n = mean_over(corr[k, model], fam)
            by_family.append([f"fold{k}", model, name, n, fmt(c), fmt(mse[k, model, None]) if fam is None else ""])
        c, n = mean_over(corr[k, model], None)
        by_dataset.append([f"fold{k}", model, "All", "all", n, fmt(c), fmt(mse[k, model, None])])
        for ds in sorted(set(dataset)):
            m = dataset == ds
            c, n = mean_over(corr[k, model], ds)
            by_dataset.append([f"fold{k}", model, ds, INDICATOR[ds], n, fmt(c),
                               fmt(float(np.mean((p[m] - target[m]) ** 2)))])

# ---------------- over folds ----------------

summary = []
for model in MODELS:
    for name, fam in FAMILIES.items():
        per_fold = np.array([mean_over(corr[k, model], fam)[0] for k in FOLDS])
        ref = np.array([mean_over(corr[k, "CASCADE"], fam)[0] for k in FOLDS])
        pooled = {n: s for k in FOLDS for n, s in corr[k, model].items()}
        c_pooled, n_pooled = mean_over(pooled, fam)
        diff = None if model == "CASCADE" else per_fold - ref
        mses = np.array([mse[k, model, None] for k in FOLDS]) if fam is None else None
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
        diff = None if model == "CASCADE" else per_fold - ref        # paired, same test neurons (Fig. 1)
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

# ---------------- write ----------------

os.makedirs(OUT, exist_ok=True)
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
    with open(os.path.join(OUT, name), "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    print(f"{name}: {len(rows)} rows")

print("\n" + "  ".join(f"{h:>12s}" for h in ["model", "family", "corr", "std", "diff", "MSE median"]))
for r in summary:
    print("  ".join(f"{str(v)[:12]:>12s}" for v in (r[0], r[1], r[4], r[5], r[6], r[11])))

"""Figure 2 layout: for one recording, dF/F and the spike rates over a short segment.

Ground truth (gray fill), CASCADE and the transformer; true spikes as black ticks. The segment shown is the
--seconds window with the most true spikes (the whole trial with --seconds 0, the default). Predictions come from
results/predictions/<TAG>.npz; nothing is retrained.

    # every test recording of every fold -> figures_fig2/<fold>/<dataset>_trial_<k>.png
    python fig2_traces.py

    # one recording for the report (vector PDF + 300 dpi PNG)
    python fig2_traces.py --fold 1 --trial 57 --out figures/example_traces.pdf
"""
import argparse, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from cascade2p import utils

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="bag5_cap5M_w16_seed0_d64_l3", help="run tag without the foldK_seed0_ prefix")
parser.add_argument("--fold", type=int, default=None, help="only this fold (default: all four)")
parser.add_argument("--trial", type=int, default=None, help="only this trial (the number in the file names)")
parser.add_argument("--seconds", type=float, default=0,
                    help="length of the segment shown (the densest one); the whole trial if shorter")
parser.add_argument("--width", type=float, default=7.0, help="figure width in inches (7 = IEEE text width)")
parser.add_argument("--out", default=None, help="output file for a single --fold/--trial figure")
args = parser.parse_args()

FS, EDGE, WIN = 7.5, 32, 16                        # same as window_transformer.py
GRAY, BLUE, GREEN = "#d0d0d0", "#257de0", "#00b894"
INDICATOR = {"DS09": "GCaMP6f", "DS10": "GCaMP6f", "DS11": "GCaMP6f", "DS12": "GCaMP6s", "DS13": "GCaMP6s",
             "DS14": "GCaMP6s", "DS15": "GCaMP6s", "DS16": "GCaMP6s", "DS30": "GCaMP8f", "DS31": "GCaMP8m",
             "DS32": "GCaMP8s"}
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})


def load_fold(fold):
    """Predictions of one fold, plus the true spike counts per frame of every test trial, read from the
    ground-truth files in data/raw (the neurons and their order come from the predictions file)."""
    pred = np.load(f"results/predictions/fold{fold}_seed0_{args.run}.npz")
    first = np.flatnonzero(np.r_[True, np.diff(pred["trial"]) != 0])     # first frame of every trial
    trial_neuron = list(pred["neuron"][first])                          # 'DS32/<file>.mat' per trial
    names, counts = [], []                         # same order and filter as window_transformer.py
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


def segment(t, c):
    """Start and end time of the segment shown: the --seconds window with the most true spikes."""
    w = int(round(args.seconds * FS))
    if w <= 0 or w >= len(c):
        return t[0], t[-1]
    start = int(np.argmax(np.convolve(c, np.ones(w), mode="valid")))
    return t[start], t[start + w - 1]


def figure(pred, names, counts, k, out):
    sel = np.flatnonzero(pred["trial"] == k)
    t = (np.arange(len(sel)) + EDGE) / FS
    c = counts[k]
    dff, gt, cas, tr = pred["dff"][sel], pred["target"][sel], pred["cascade"][sel], pred["transformer"][sel]
    s0, s1 = segment(t, c)
    st = np.repeat(t, c.astype(int))

    fig, (a0, a1) = plt.subplots(2, 1, sharex=True, figsize=(args.width, 2.2), gridspec_kw={"height_ratios": [1, 1.5]})
    a0.plot(t, dff, color="#555555", lw=0.8)
    a1.fill_between(t, gt, color=GRAY, lw=0)
    a1.plot(t, cas, color=BLUE, lw=1.1)
    a1.plot(t, tr, color=GREEN, lw=1.1)
    shown = (t >= s0) & (t <= s1)
    top = max(gt[shown].max(), cas[shown].max(), tr[shown].max(), 1e-3)
    a1.vlines(st, -0.08 * top, -0.01 * top, color="black", lw=1)
    a0.set_xlim(s0, s1)
    a0.set_ylim(dff[shown].min() - 0.05 * np.ptp(dff[shown]), dff[shown].max() + 0.05 * np.ptp(dff[shown]))
    a1.set_ylim(-0.1 * top, 1.08 * top)
    a0.set_ylabel(r"$\Delta F/F$"); a1.set_ylabel("spike rate"); a1.set_xlabel("time (s)")
    r = lambda y: np.corrcoef(y, gt)[0, 1] if gt.std() > 0 and y.std() > 0 else np.nan
    ds = names[k][:4]
    a0.set_title(f"{INDICATOR.get(ds, ds)} ({ds}), trial correlation: CASCADE {r(cas):.2f}, "
                 f"transformer {r(tr):.2f}", loc="left", fontsize=7, x=-0.45 / args.width)     # starts under the y label
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=GRAY), Line2D([], [], color="black", marker="|", ls="none", ms=6),
                Line2D([], [], color=BLUE), Line2D([], [], color=GREEN)],
               ["ground truth", "true spikes", "CASCADE", "transformer"],
               frameon=False, ncol=4, fontsize=6, loc="upper center",
               handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.3)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=300 if out.endswith(".pdf") else 200)
    if out.endswith(".pdf"):
        fig.savefig(out[:-4] + ".png", dpi=300)
    plt.close(fig)


folds = [args.fold] if args.fold is not None else [0, 1, 2, 3]
for fold in folds:
    pred, names, counts = load_fold(fold)
    trials = [args.trial] if args.trial is not None else range(len(names))
    for k in trials:
        if counts[k].sum() == 0:
            continue
        out = args.out if (args.out and args.trial is not None) else \
            f"figures_fig2/fold{fold}/{names[k][:4]}_trial_{k:03d}.png"
        figure(pred, names, counts, k, out)
    print(f"fold {fold}: done ({len(trials)} trials)")

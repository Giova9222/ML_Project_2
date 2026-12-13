"""Leave-one-dataset-out: generalisation to a dataset (laboratory, preparation) never seen in training.

Reads results/predictions/lodo_<DSxx>_seed0_<RUN>.npz (one run of window_transformer.py --lodo DSxx per held-out
dataset; both models trained without that dataset) and writes

  results/summary/lodo_by_dataset.csv   per held-out dataset: correlation per neuron of both models, paired
                                        difference, neurons where the transformer is better, Wilcoxon p
  report/figures/lodo.pdf               paired difference per held-out dataset (one dot per neuron, bar = mean)

Same metric as make_tables.py: Pearson correlation per neuron (trials concatenated, edges already trimmed),
neurons without spikes skipped; broken trials (noise level > 50) excluded.

    python make_tables_lodo.py                  # every lodo_*.npz found
"""
import argparse, csv, glob, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="bag5_cap5M_w16_seed0_d64_l3", help="run tag without the lodo_DSxx_seed0_ prefix")
parser.add_argument("--out", default="results/summary/lodo_by_dataset.csv")
parser.add_argument("--fig", default="report/figures/lodo.pdf")
args = parser.parse_args()

BROKEN = 50
INDICATOR = {"DS09": "GCaMP6f", "DS10": "GCaMP6f", "DS11": "GCaMP6f", "DS12": "GCaMP6s", "DS13": "GCaMP6s",
             "DS14": "GCaMP6s", "DS15": "GCaMP6s", "DS16": "GCaMP6s", "DS30": "GCaMP8f", "DS31": "GCaMP8m",
             "DS32": "GCaMP8s"}
COLORS = {"cascade": "#257de0", "transformer": "#00b894"}
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})


def neuron_scores(neuron, target, pred, frames):
    out = {}
    for n in np.unique(neuron[frames]):
        m = frames & (neuron == n)
        if target[m].std() > 0:
            out[n] = np.corrcoef(pred[m], target[m])[0, 1] if pred[m].std() > 0 else np.nan
    return out


files = sorted(glob.glob(f"results/predictions/lodo_*_seed0_{args.run}.npz"))
if not files:
    raise SystemExit(f"no results/predictions/lodo_*_seed0_{args.run}.npz: run window_transformer.py --lodo DSxx first")

rows, per_neuron = [], {}
for path in files:
    ds = re.search(r"lodo_(DS\d+)", path).group(1)
    d = np.load(path)
    frames = d["noise_level"] <= BROKEN
    sc = {m: neuron_scores(d["neuron"], d["target"], d[m], frames) for m in COLORS}
    common = [n for n in sc["cascade"] if np.isfinite(sc["cascade"][n]) and np.isfinite(sc["transformer"].get(n, np.nan))]
    c = np.array([sc["cascade"][n] for n in common])
    t = np.array([sc["transformer"][n] for n in common])
    diff = t - c
    per_neuron[ds] = diff
    p = wilcoxon(diff).pvalue if len(diff) > 1 and np.any(diff != 0) else np.nan
    rows.append([ds, INDICATOR.get(ds, ds), len(common), f"{c.mean():.4f}", f"{t.mean():.4f}", f"{diff.mean():+.4f}",
                 f"{int((diff > 0).sum())}/{len(diff)}", f"{p:.3g}"])

all_diff = np.concatenate(list(per_neuron.values()))
rows.append(["All", "", len(all_diff), "", "", f"{all_diff.mean():+.4f}", f"{int((all_diff > 0).sum())}/{len(all_diff)}",
             f"{wilcoxon(all_diff).pvalue:.3g}" if len(all_diff) > 1 else ""])
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w", newline="") as f:
    csv.writer(f).writerows([["held_out", "indicator", "neurons", "cascade", "transformer", "difference",
                              "transformer_better", "wilcoxon_p"]] + rows)
for r in rows:
    print("  ".join(str(v) for v in r))

# ---------------- figure: paired difference per held-out dataset ----------------

dss = list(per_neuron)
fig, ax = plt.subplots(figsize=(3.45, 2.2))
rng = np.random.default_rng(0)
for i, ds in enumerate(dss):
    dfs = per_neuron[ds]
    ax.bar(i, dfs.mean(), 0.6, color="#00b894", alpha=0.6, zorder=2)
    ax.plot(i + rng.uniform(-0.18, 0.18, len(dfs)), dfs, "o", ms=1.8, color="#333333", alpha=0.7, zorder=3)
ax.axhline(0, color="#333333", lw=0.8)
ax.set_xticks(range(len(dss)))
ax.set_xticklabels([f"{ds[2:]}\n{INDICATOR.get(ds, '').replace('GCaMP', '')}\n{len(per_neuron[ds])}" for ds in dss],
                   fontsize=6)
ax.text(-0.02, -0.03, "DS\nGCaMP\n$n$", transform=ax.transAxes, ha="right", va="top", fontsize=6, color="#555555")
ax.set_ylabel("transformer − CASCADE\n(correlation per neuron)")
ax.set_xlabel("held-out dataset (never seen in training)")
fig.tight_layout()
os.makedirs(os.path.dirname(args.fig) or ".", exist_ok=True)
fig.savefig(args.fig)
fig.savefig(args.fig.rsplit(".", 1)[0] + ".png", dpi=300)
print("saved", args.out, "and", args.fig)

"""Figure 1: gain in correlation over CASCADE, overall and per indicator (4-fold cross-validation).
Bars = mean over folds of the paired difference (same test neurons), error bars = std over folds.
Values from results/summary/cv_summary.csv and cv_by_indicator.csv (made by make_tables.py).

    python report/make_fig_results.py
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY = os.path.join(HERE, "..", "results", "summary")
MODEL = "Transformer"

rows = lambda f: list(csv.DictReader(open(os.path.join(SUMMARY, f))))
overall = next(r for r in rows("cv_summary.csv") if r["model"] == MODEL and r["family"] == "All")
per_ind = [r for r in rows("cv_by_indicator.csv") if r["model"] == MODEL]

groups = ["All"] + [r["indicator"].replace("GCaMP", "") for r in per_ind]
n = [int(overall["neurons"])] + [int(r["neurons"]) for r in per_ind]
mean = [float(overall["diff_vs_cascade_mean"])] + [float(r["diff_vs_cascade_mean"]) for r in per_ind]
std = [float(overall["diff_vs_cascade_std"])] + [float(r["diff_vs_cascade_std"]) for r in per_ind]

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#9c9c9c", "xtick.color": "#444444",
                     "ytick.color": "#444444", "axes.labelcolor": "#333333"})

x = np.arange(len(groups)) + np.array([0] + [.6] * (len(groups) - 1))      # gap after "All"
fig, ax = plt.subplots(figsize=(3.45, 2.2))
ax.bar(x, mean, 0.55, yerr=std, color="#00b894", zorder=3, error_kw=dict(ecolor="#555555", elinewidth=0.8, capsize=2))
ax.axhline(0, color="#333333", lw=0.8, zorder=4)
ax.set_xticks(x)
ax.set_xticklabels([f"{g}\n$n$={k}" for g, k in zip(groups, n)], fontsize=7)
ax.set_xlabel("GCaMP indicator", fontsize=7)
ax.set_ylabel("correlation gain\nover CASCADE")
ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
ax.set_ylim(-0.015, 0.05)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "results_overview.pdf"))
fig.savefig(os.path.join(HERE, "figures", "results_overview.png"), dpi=220)
print("values:", dict(zip(groups, zip(mean, std))))

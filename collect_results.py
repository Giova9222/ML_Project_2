"""Collect all score tables of tonight's runs (Slurm job id >= MIN_JOB) from logs/window_*.out and
logs/moment_*.out, and write/print:

  1. results/summary/all_runs.csv : every value (run, dataset, neurons, model, corr, MSE, AUC)
  2. per run, every dataset and the overall / GCaMP6 / GCaMP8 scores (neuron-weighted)
  3. cross-validation: mean +- std over the folds for every model variant, the difference to CASCADE
     (paired, same neurons), and the score pooled over all test neurons

    python collect_results.py            # everything from tonight
    python collect_results.py fold       # only runs whose name contains 'fold'
"""
import glob, os, re, csv, sys
import numpy as np

MIN_JOB = 5228500          # tonight's first runs on split 1; older logs are ignored

pattern = next((a for a in sys.argv[1:] if not a.startswith("-")), "")
G6 = {f"DS{i:02d}" for i in range(6, 17)}
G8 = {"DS30", "DS31", "DS32"}
MODEL_NAMES = {"transformer (average)": "transformer", "transformer": "transformer", "our transformer": "transformer",
               "CASCADE": "cascade", "MOMENT-base + linear": "moment", "MOMENT-small + linear": "moment",
               "MOMENT-large + linear": "moment"}

# ---------------- read the logs ----------------

paths = []
for path in glob.glob("logs/window_*.out") + glob.glob("logs/moment_*.out"):
    m = re.match(r"(window|moment)_(\d+)\.out$", os.path.basename(path))
    if m and int(m.group(2)) >= MIN_JOB:
        paths.append((int(m.group(2)), m.group(1), path))

line_re = re.compile(r"\s+(transformer \(average\)|transformer|CASCADE|our transformer|"
                     r"MOMENT-\w+ \+ linear)\s+corr (\S+)\s+MSE (\S+)(?:\s+AUC (\S+))?")
rows = []
for job, kind, path in sorted(paths):
    tag = None if kind == "window" else f"moment_linear_{job}"
    ds, n = None, 0
    for line in open(path, errors="ignore"):
        m = re.match(r"run (\S+)", line)
        if m:                                  # MOMENT logs before Dec 9 have no run line: moment_linear_<job>
            tag = m.group(1)
            continue
        m = re.match(r"--- (.+?): (\d+) neurons", line)
        if m and tag:
            ds = "ALL" if m.group(1).startswith("all") else m.group(1)
            n = int(m.group(2))
            continue
        m = line_re.match(line)
        # MOMENT logs repeat the transformer and CASCADE of whatever --tag they compared with: keep MOMENT only
        if m and kind == "moment" and not m.group(1).startswith("MOMENT"):
            continue
        if m and tag and ds:
            rows.append(dict(job=job, run=tag, dataset=ds, neurons=n, model=MODEL_NAMES[m.group(1)],
                             corr=float(m.group(2)), mse=float(m.group(3)),
                             auc=float(m.group(4)) if m.group(4) else ""))

os.makedirs("results/summary", exist_ok=True)
with open("results/summary/all_runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["job", "run", "dataset", "neurons", "model", "corr", "mse", "auc"])
    w.writeheader()
    w.writerows(rows)

table = {}                                     # last occurrence wins if a run was repeated
for r in rows:
    table[(r["run"], r["dataset"], r["model"])] = r
runs = [r for r in dict.fromkeys(r["run"] for r in rows) if pattern in r]


def models_of(run):
    return [mo for mo in ("transformer", "moment", "cascade") if (run, "ALL", mo) in table]


def family(run, model, members):
    sel = [r for (ru, ds, mo), r in table.items() if ru == run and mo == model and ds in members]
    tot = sum(r["neurons"] for r in sel)
    return (sum(r["corr"] * r["neurons"] for r in sel) / tot, tot) if tot else (float("nan"), 0)


# ---------------- 1. every run, every dataset ----------------

for run in runs:
    print(f"\n## {run}")
    mods = models_of(run)
    print(f"{'dataset':8s} {'n':>3s}  " + "  ".join(f"{mo:>15s}" for mo in mods) + "   (corr / MSE)")
    datasets = sorted({ds for (ru, ds, mo) in table if ru == run and ds != "ALL"})
    for ds in datasets + ["ALL"]:
        cells, n = [], 0
        for mo in mods:
            r = table.get((run, ds, mo))
            cells.append(f"{r['corr']:.4f}/{r['mse']:.4f}" if r else f"{'-':>15s}")
            n = r["neurons"] if r else n
        print(f"{ds:8s} {n:3d}  " + "  ".join(f"{c:>15s}" for c in cells))
    for name, fam in (("GCaMP6", G6), ("GCaMP8", G8)):
        vals = [family(run, mo, fam) for mo in mods]
        print(f"{name:8s} {vals[0][1]:3d}  " + "  ".join(f"{v:>15.4f}" for v, _ in vals))

# ---------------- 2. cross-validation summary ----------------

folds = {}
for run in runs:
    m = re.match(r"fold(\d)_seed\d+_(.+)", run)
    if m:
        folds.setdefault(m.group(2), {})[int(m.group(1))] = run

if folds:
    print("\n\n######## CROSS-VALIDATION: mean +- std over folds (sample std), paired difference to CASCADE,"
          " and pooled over all test neurons")
for variant, by_fold in folds.items():
    fold_runs = [by_fold[k] for k in sorted(by_fold)]
    print(f"\n## {variant}   folds {sorted(by_fold)}")
    for mo in ("transformer", "moment", "cascade"):
        if not all((r, "ALL", mo) in table for r in fold_runs):
            continue
        line = f"  {mo:11s}"
        for name, fam in (("ALL", None), ("G6", G6), ("G8", G8)):
            per_fold = [table[(r, "ALL", mo)]["corr"] if fam is None else family(r, mo, fam)[0] for r in fold_runs]
            sd = np.std(per_fold, ddof=1) if len(per_fold) > 1 else float("nan")
            line += f"   {name} {np.mean(per_fold):.4f} +- {sd:.4f}"
            if mo != "cascade" and all((r, "ALL", "cascade") in table for r in fold_runs):
                ref = [table[(r, "ALL", "cascade")]["corr"] if fam is None else family(r, "cascade", fam)[0]
                       for r in fold_runs]
                d = np.array(per_fold) - np.array(ref)
                line += f" (diff {d.mean():+.4f} +- {np.std(d, ddof=1) if len(d) > 1 else float('nan'):.4f})"
        mses = [table[(r, "ALL", mo)]["mse"] for r in fold_runs]
        line += f"   MSE {np.mean(mses):.4f} +- {np.std(mses, ddof=1) if len(mses) > 1 else float('nan'):.4f}" \
                f" (median {np.median(mses):.4f})"
        print(line)
        # pooled over all neurons of all folds, per dataset
        pooled = {}
        for r in fold_runs:
            for (ru, ds, m2), row in table.items():
                if ru == r and m2 == mo and ds != "ALL":
                    s, n = pooled.get(ds, (0.0, 0))
                    pooled[ds] = (s + row["corr"] * row["neurons"], n + row["neurons"])
        tot_n = sum(n for _, n in pooled.values())
        print(f"  {'':11s}   pooled over {tot_n} neurons: ALL {sum(s for s, _ in pooled.values()) / tot_n:.4f}   " +
              "  ".join(f"{ds} {s / n:.3f}(n={n})" for ds, (s, n) in sorted(pooled.items())))

print(f"\n{len(runs)} runs, {len(rows)} rows -> results/summary/all_runs.csv")

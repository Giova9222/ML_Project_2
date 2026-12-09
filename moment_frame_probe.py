"""Baseline: public pretrained time-series foundation model (MOMENT, AutonLab), frozen,
+ a ridge regression on top that predicts the spike rate in every frame.

MOMENT gives one embedding per 8-frame patch. To get one embedding per frame we run it 8 times,
shifting the trace by 0..7 frames, and give every frame the embedding of the patch it sits at the
centre of. Training data comes from CASCADE's own preprocessing, as for the transformer (noise
levels 2..7, `--copies` noisy copies per neuron and level). Target = spike counts smoothed with the
same Gaussian as everywhere else (sigma 0.2 s). Ridge regression, strength picked on the val neurons,
scored on the test neurons. The transformer and CASCADE are scored on exactly the same frames
(from results/predictions/<tag>.npz of the main run, which must have run first on the same fold:
it builds the work/fold<k>_seed0 folders read here).

    python -u moment_frame_probe.py --fold 0 --split_seed 0          # after window_transformer.py --fold 0
"""
import argparse, glob, os
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from momentfm import MOMENTPipeline
from cascade2p import utils

parser = argparse.ArgumentParser()
parser.add_argument("--size", choices=["small", "base", "large"], default="base")
parser.add_argument("--split_seed", type=int, default=1)
parser.add_argument("--fold", type=int, default=None, help="use the cross-validation fold folders work/fold<k>_seed<s>")
parser.add_argument("--tag", default=None,
                    help="main run whose predictions are compared (default: <fold or split>_bag5_cap5M_w16_seed0_d64_l3)")
parser.add_argument("--copies", type=int, default=2, help="noisy copies per neuron and noise level (training)")
parser.add_argument("--frames_per_trace", type=int, default=500, help="random frames kept per training trace")
args = parser.parse_args()

FS = 7.5
SEQ, PATCH = 512, 8                     # MOMENT input length and patch length
EDGE = 32                               # same trimming as the main runs
SIGMA = 0.2 * FS                        # target smoothing, as in the main runs
SPLIT = f"work/fold{args.fold}_seed{args.split_seed}" if args.fold is not None else f"work/split_seed{args.split_seed}"
NAME = f"fold{args.fold}_seed{args.split_seed}" if args.fold is not None else f"split{args.split_seed}"
TAG = args.tag or f"{NAME}_bag5_cap5M_w16_seed0_d64_l3"
print(f"run {NAME}_moment_{args.size}", flush=True)
rng = np.random.default_rng(0)
torch.manual_seed(0)

moment = MOMENTPipeline.from_pretrained(f"AutonLab/MOMENT-1-{args.size}", model_kwargs={"task_name": "embedding"})
moment.init()
moment = moment.cuda().eval()
print(f"MOMENT-1-{args.size} loaded (frozen)", flush=True)


# ---------------- data ----------------

def load_folder(folder):
    """Val / test recordings, read exactly like window_transformer.py does."""
    ds = os.path.basename(folder)
    recs = []
    for path in sorted(glob.glob(os.path.join(folder, "*.mat"))):
        name = f"{ds[:4]}/{os.path.basename(path)}"
        for rec in utils.load_recordings_from_file(path):
            t_new = np.arange(rec["t"][0], rec["t"][-1], 1 / FS)
            dff = np.interp(t_new, rec["t"], rec["dff"])
            dff[0] = dff[1]
            counts, _ = np.histogram(rec["spikes"], bins=np.append(t_new, t_new[-1] + 1 / FS))
            if len(dff) > 2 * EDGE + 16:                       # same filter as the main runs (window 16)
                recs.append((name, ds[:4], dff, counts))
    return recs


def load_part(part):
    return [r for folder in sorted(glob.glob(f"{SPLIT}/{part}/*")) for r in load_folder(folder)]


def load_train_cascade(noise_levels=range(2, 8)):
    """Training traces from CASCADE's own preprocessing, as in window_transformer.py: resampled to 7.5 Hz,
    noise added up to each level 2..7, unreadable trials skipped by CASCADE. Keeps `--copies` per neuron."""
    recs = []
    for folder in sorted(glob.glob(f"{SPLIT}/train/*")):
        ds = os.path.basename(folder)[:4]
        for level in noise_levels:
            traces, events, _, _ = utils.calibrated_ground_truth_artificial_noise(
                os.path.abspath(folder), level, FS, 1, verbose=0)
            for k, (tr, ev) in enumerate(zip(traces, events)):
                if tr is None:
                    continue
                for c in rng.choice(tr.shape[1], min(args.copies, tr.shape[1]), replace=False):
                    ok = ~np.isnan(tr[:, c])
                    dff, counts = tr[ok, c], np.nan_to_num(ev[ok, c])
                    if len(dff) > 2 * EDGE + 16:
                        recs.append((f"{ds}/{k}", ds, dff, counts))
        print(f"  {ds}: loaded", flush=True)
    return recs


@torch.no_grad()
def patch_embeddings(trace):
    """One embedding per 8-frame patch (patch j = frames 8j .. 8j+7 of `trace`)."""
    n = int(np.ceil(len(trace) / SEQ))
    x = np.zeros((n, SEQ), np.float32)
    mask = np.zeros((n, SEQ), np.float32)
    for c in range(n):
        piece = trace[c * SEQ:(c + 1) * SEQ]
        x[c, :len(piece)] = piece
        mask[c, :len(piece)] = 1
    out = moment.embed(x_enc=torch.tensor(x).unsqueeze(1).cuda(), input_mask=torch.tensor(mask).cuda(),
                       reduction="none").embeddings                                  # [chunks, 1, 64, d]
    return out[:, 0].reshape(-1, out.shape[-1]).float().cpu().numpy()


def frame_embeddings(trace):
    """One embedding per frame: shift by 0..7 so every frame is the centre (position 4) of some patch."""
    emb = None
    for o in range(PATCH):
        e = patch_embeddings(trace[o:])
        centres = o + PATCH * np.arange(len(e)) + PATCH // 2
        ok = centres < len(trace)
        if emb is None:
            emb = np.zeros((len(trace), e.shape[1]), np.float32)
        emb[centres[ok]] = e[ok]
    return emb[EDGE:-EDGE]                     # trimmed like the main runs


def build(recs, subsample=False):
    F, Y, C, D, N, T = [], [], [], [], [], []
    for t, (name, ds, dff, counts) in enumerate(recs):
        emb = frame_embeddings(dff)
        rate = gaussian_filter1d(counts.astype(float), SIGMA)[EDGE:-EDGE]   # smoothed before trimming
        cnt = counts[EDGE:-EDGE]
        if subsample:                          # training: uniform random frames, so the rate stays unbiased
            keep = np.sort(rng.choice(len(rate), min(len(rate), args.frames_per_trace), replace=False))
            emb, rate, cnt = emb[keep], rate[keep], cnt[keep]
        F.append(emb)
        Y.append(rate)
        C.append(cnt)
        D.append(np.full(len(rate), ds))
        N.append(np.full(len(rate), name))
        T.append(np.full(len(rate), t))
    return (np.concatenate(F), np.concatenate(Y).astype(np.float32), np.concatenate(C),
            np.concatenate(D), np.concatenate(N), np.concatenate(T))


Ftr, Ytr, _, _, _, _ = build(load_train_cascade(), subsample=True)
print(f"train frames {len(Ytr)}", flush=True)
Fva, Yva, _, _, Nva, _ = build(load_part("val"))
Fte, Yte, Cte, Dte, Nte, Tte = build(load_part("test"))
print(f"val frames {len(Yva)}, test frames {len(Yte)} ({(Cte > 0).mean():.1%} with a spike)", flush=True)


# ---------------- ridge regression on the frozen embeddings (closed form) ----------------

mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
d = Ftr.shape[1] + 1
XtX = torch.zeros(d, d, dtype=torch.float64, device="cuda")
Xty = torch.zeros(d, dtype=torch.float64, device="cuda")
for i in range(0, len(Ftr), 200_000):                             # accumulate X'X and X'y in chunks
    X = torch.tensor((Ftr[i:i + 200_000] - mu) / sd, dtype=torch.float64, device="cuda")
    X = torch.cat([X, torch.ones(len(X), 1, dtype=torch.float64, device="cuda")], 1)     # bias column
    y = torch.tensor(Ytr[i:i + 200_000], dtype=torch.float64, device="cuda")
    XtX += X.T @ X
    Xty += X.T @ y
del X, y


def predict(F, w):
    X = torch.tensor((F - mu) / sd, dtype=torch.float64, device="cuda")
    return (X @ w[:-1] + w[-1]).clamp(min=0).cpu().numpy()          # rates are not negative


def corr_per_neuron(pred, target, names, mask=None):
    mask = np.ones(len(pred), bool) if mask is None else mask
    scores = []
    for n in np.unique(names[mask]):
        m = mask & (names == n)
        if target[m].std() > 0 and pred[m].std() > 0:
            scores.append(np.corrcoef(pred[m], target[m])[0, 1])
    return np.nanmean(scores)


best = None
for lam in [1e-2, 1e-1, 1, 10, 100, 1000, 1e4]:          # ridge strength picked on the val neurons
    reg = lam * len(Ytr) * torch.eye(XtX.shape[0], dtype=torch.float64, device="cuda") / 1e4
    reg[-1, -1] = 0                                        # no penalty on the bias
    w = torch.linalg.solve(XtX + reg, Xty)
    c = corr_per_neuron(predict(Fva, w), Yva, Nva)
    print(f"  ridge {lam:g}: val corr {c:.4f}", flush=True)
    if best is None or c > best[0]:
        best = (c, lam, w)
print(f"  picked ridge {best[1]:g} (val corr {best[0]:.4f})", flush=True)
Pte = predict(Fte, best[2])


# ---------------- metrics ----------------

def auc(score, label):
    """Area under the ROC curve (rank formula, ties averaged)."""
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = np.bincount(inv, ranks)[inv] / counts[inv]
    n_pos, n_neg = label.sum(), (~label).sum()
    return (ranks[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


models = {f"MOMENT-{args.size} + linear": Pte}
pred_file = f"results/predictions/{TAG}.npz"
if os.path.exists(pred_file):
    pr = np.load(pred_file)
    if len(pr["target"]) == len(Yte):
        models["transformer"] = pr["transformer"]
        models["CASCADE"] = pr["cascade"]
    else:
        print(f"predictions file has {len(pr['target'])} frames, test has {len(Yte)}: comparison skipped", flush=True)
else:
    print(f"{pred_file} not found: comparison skipped", flush=True)

spike = Cte > 0
print(f"\ntest: {len(np.unique(Nte))} neurons, {len(Yte)} frames")
print("corr = correlation per neuron with the smoothed ground truth (main metric); "
      "MSE on the rate; AUC = spike in this frame or not, rate as score")
for ds in sorted(set(Dte)) + ["all"]:
    m = np.ones(len(Yte), bool) if ds == "all" else Dte == ds
    print(f"--- {ds}: {len(np.unique(Nte[m]))} neurons")
    for name, p in models.items():
        a = auc(p[m], spike[m]) if spike[m].any() and not spike[m].all() else float("nan")
        print(f"  {name:24s} corr {corr_per_neuron(p, Yte, Nte, m):.4f}  "
              f"MSE {np.mean((p[m] - Yte[m]) ** 2):.4f}  AUC {a:.3f}")

os.makedirs("results/predictions", exist_ok=True)
np.savez(f"results/predictions/moment_linear_{args.size}_{NAME}.npz",
         moment=Pte, target=Yte, counts=Cte, dataset=Dte, neuron=Nte, trial=Tte)
print("saved MOMENT predictions", flush=True)

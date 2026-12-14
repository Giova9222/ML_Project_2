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

    python -u models/moment_frame_probe.py --fold 0 --split_seed 0          # after window_transformer.py --fold 0
"""
import argparse, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root: common, cascade2p
from types import SimpleNamespace
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from cascade2p import utils
from common import EDGE, FS, SMOOTHING, WIN, load_trials, neuron_scores

SEQ, PATCH = 512, 8                     # MOMENT input length and patch length
SIGMA = SMOOTHING * FS                  # target smoothing, as in the main runs
NOISE_LEVELS = range(2, 8)              # training noise levels, as CASCADE and the transformer
RIDGE = [1e-2, 1e-1, 1, 10, 100, 1000, 1e4]       # ridge strengths tried on the val neurons
CHUNK = 200_000                         # training frames per block when accumulating X'X and X'y


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["small", "base", "large"], default="base")
    parser.add_argument("--split_seed", type=int, default=1)
    parser.add_argument("--fold", type=int, default=None,
                        help="use the cross-validation fold folders work/fold<k>_seed<s>")
    parser.add_argument("--tag", default=None,
                        help="main run whose predictions are compared (default: <fold or split>_bag5_cap5M_w16_seed0_d64_l3)")
    parser.add_argument("--copies", type=int, default=2, help="noisy copies per neuron and noise level (training)")
    parser.add_argument("--frames_per_trace", type=int, default=500, help="random frames kept per training trace")
    return parser.parse_args()


def load_moment(size):
    """MOMENT-1-<size> in embedding mode, frozen, on the GPU."""
    from momentfm import MOMENTPipeline
    moment = MOMENTPipeline.from_pretrained(f"AutonLab/MOMENT-1-{size}", model_kwargs={"task_name": "embedding"})
    moment.init()
    moment = moment.cuda().eval()
    print(f"MOMENT-1-{size} loaded (frozen)", flush=True)
    return moment


# ---------------- data ----------------

def load_part(split, part):
    """Val / test recordings: (neuron, dataset, dff, counts) per trial, read exactly like window_transformer.py."""
    return [r for folder in sorted(glob.glob(f"{split}/{part}/*")) for r in load_trials(folder)]


def load_train_cascade(split, copies, rng):
    """Training traces from CASCADE's own preprocessing, as in window_transformer.py: resampled to 7.5 Hz,
    noise added up to each level 2..7, unreadable trials skipped by CASCADE. Keeps `copies` per neuron."""
    recs = []
    for folder in sorted(glob.glob(f"{split}/train/*")):
        ds = os.path.basename(folder)[:4]
        for level in NOISE_LEVELS:
            traces, events, _, _ = utils.calibrated_ground_truth_artificial_noise(
                os.path.abspath(folder), level, FS, 1, verbose=0)
            for k, (tr, ev) in enumerate(zip(traces, events)):
                if tr is None:
                    continue
                for c in rng.choice(tr.shape[1], min(copies, tr.shape[1]), replace=False):
                    ok = ~np.isnan(tr[:, c])
                    dff, counts = tr[ok, c], np.nan_to_num(ev[ok, c])
                    if len(dff) > 2 * EDGE + WIN:
                        recs.append((f"{ds}/{k}", ds, dff, counts))
        print(f"  {ds}: loaded", flush=True)
    return recs


# ---------------- frozen MOMENT embeddings ----------------

@torch.no_grad()
def patch_embeddings(moment, trace):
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


def frame_embeddings(moment, trace):
    """One embedding per frame: shift by 0..7 so every frame is the centre (position 4) of some patch."""
    emb = None
    for o in range(PATCH):
        e = patch_embeddings(moment, trace[o:])
        centres = o + PATCH * np.arange(len(e)) + PATCH // 2
        ok = centres < len(trace)
        if emb is None:
            emb = np.zeros((len(trace), e.shape[1]), np.float32)
        emb[centres[ok]] = e[ok]
    return emb[EDGE:-EDGE]                     # trimmed like the main runs


def build(moment, recs, rng=None, frames_per_trace=None):
    """Frames of all recordings: embedding, target rate, spike count, dataset, neuron and trial index. With rng
    (training), `frames_per_trace` uniform random frames per trace, so the rate stays unbiased."""
    F, Y, C, D, N, T = [], [], [], [], [], []
    for t, (name, ds, dff, counts) in enumerate(recs):
        emb = frame_embeddings(moment, dff)
        rate = gaussian_filter1d(counts.astype(float), SIGMA)[EDGE:-EDGE]   # smoothed before trimming
        cnt = counts[EDGE:-EDGE]
        if rng is not None:
            keep = np.sort(rng.choice(len(rate), min(len(rate), frames_per_trace), replace=False))
            emb, rate, cnt = emb[keep], rate[keep], cnt[keep]
        F.append(emb)
        Y.append(rate)
        C.append(cnt)
        D.append(np.full(len(rate), ds))
        N.append(np.full(len(rate), name))
        T.append(np.full(len(rate), t))
    return SimpleNamespace(emb=np.concatenate(F), rate=np.concatenate(Y).astype(np.float32),
                           counts=np.concatenate(C), dataset=np.concatenate(D), neuron=np.concatenate(N),
                           trial=np.concatenate(T))


# ---------------- ridge regression on the frozen embeddings (closed form) ----------------

class Ridge:
    """Linear read-out on standardized embeddings plus a bias, rates clipped at 0. X'X and X'y are accumulated
    once in float64 on the GPU; every ridge strength is then one linear solve."""

    def __init__(self, F, Y):
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-6
        self.n = len(Y)
        d = F.shape[1] + 1
        self.XtX = torch.zeros(d, d, dtype=torch.float64, device="cuda")
        self.Xty = torch.zeros(d, dtype=torch.float64, device="cuda")
        for i in range(0, len(F), CHUNK):
            X = torch.tensor((F[i:i + CHUNK] - self.mu) / self.sd, dtype=torch.float64, device="cuda")
            X = torch.cat([X, torch.ones(len(X), 1, dtype=torch.float64, device="cuda")], 1)     # bias column
            y = torch.tensor(Y[i:i + CHUNK], dtype=torch.float64, device="cuda")
            self.XtX += X.T @ X
            self.Xty += X.T @ y

    def solve(self, lam):
        reg = lam * self.n * torch.eye(self.XtX.shape[0], dtype=torch.float64, device="cuda") / 1e4
        reg[-1, -1] = 0                                        # no penalty on the bias
        return torch.linalg.solve(self.XtX + reg, self.Xty)

    def predict(self, F, w):
        X = torch.tensor((F - self.mu) / self.sd, dtype=torch.float64, device="cuda")
        return (X @ w[:-1] + w[-1]).clamp(min=0).cpu().numpy()          # rates are not negative


def corr_per_neuron(pred, target, names, mask=None):
    """Mean over neurons of the correlation (neurons without spikes or with a constant prediction skipped)."""
    return np.nanmean(list(neuron_scores(names, target, pred, mask).values()))


def fit_ridge(train, val):
    """The ridge read-out with the strength that gives the best correlation on the val neurons."""
    ridge = Ridge(train.emb, train.rate)
    best = None
    for lam in RIDGE:
        w = ridge.solve(lam)
        c = corr_per_neuron(ridge.predict(val.emb, w), val.rate, val.neuron)
        print(f"  ridge {lam:g}: val corr {c:.4f}", flush=True)
        if best is None or c > best[0]:
            best = (c, lam, w)
    print(f"  picked ridge {best[1]:g} (val corr {best[0]:.4f})", flush=True)
    return ridge, best[2]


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


def report(test, models):
    """Correlation per neuron, MSE and frame-wise AUC of every model, per dataset and over all test neurons."""
    spike = test.counts > 0
    print(f"\ntest: {len(np.unique(test.neuron))} neurons, {len(test.rate)} frames")
    print("corr = correlation per neuron with the smoothed ground truth (main metric); "
          "MSE on the rate; AUC = spike in this frame or not, rate as score")
    for ds in sorted(set(test.dataset)) + ["all"]:
        m = np.ones(len(test.rate), bool) if ds == "all" else test.dataset == ds
        print(f"--- {ds}: {len(np.unique(test.neuron[m]))} neurons")
        for name, p in models.items():
            a = auc(p[m], spike[m]) if spike[m].any() and not spike[m].all() else float("nan")
            print(f"  {name:24s} corr {corr_per_neuron(p, test.rate, test.neuron, m):.4f}  "
                  f"MSE {np.mean((p[m] - test.rate[m]) ** 2):.4f}  AUC {a:.3f}")


def main():
    args = parse_args()
    split = f"work/fold{args.fold}_seed{args.split_seed}" if args.fold is not None else f"work/split_seed{args.split_seed}"
    name = f"fold{args.fold}_seed{args.split_seed}" if args.fold is not None else f"split{args.split_seed}"
    tag = args.tag or f"{name}_bag5_cap5M_w16_seed0_d64_l3"
    print(f"run {name}_moment_{args.size}", flush=True)
    rng = np.random.default_rng(0)          # copies and frames of the training traces, in this order
    np.random.seed(0)                       # the noise CASCADE adds to the training traces (np.random)
    torch.manual_seed(0)
    moment = load_moment(args.size)

    train = build(moment, load_train_cascade(split, args.copies, rng), rng, args.frames_per_trace)
    print(f"train frames {len(train.rate)}", flush=True)
    val = build(moment, load_part(split, "val"))
    test = build(moment, load_part(split, "test"))
    print(f"val frames {len(val.rate)}, test frames {len(test.rate)} ({(test.counts > 0).mean():.1%} with a spike)",
          flush=True)

    ridge, w = fit_ridge(train, val)
    prediction = ridge.predict(test.emb, w)

    models = {f"MOMENT-{args.size} + linear": prediction}       # + the main run on the same frames, if found
    pred_file = f"results/predictions/{tag}.npz"
    if os.path.exists(pred_file):
        pr = np.load(pred_file)
        if len(pr["target"]) == len(test.rate):
            models["transformer"] = pr["transformer"]
            models["CASCADE"] = pr["cascade"]
        else:
            print(f"predictions file has {len(pr['target'])} frames, test has {len(test.rate)}: comparison skipped",
                  flush=True)
    else:
        print(f"{pred_file} not found: comparison skipped", flush=True)
    report(test, models)

    os.makedirs("results/predictions", exist_ok=True)
    np.savez_compressed(f"results/predictions/moment_linear_{args.size}_{name}.npz",
                        moment=prediction, target=test.rate, counts=test.counts, dataset=test.dataset, neuron=test.neuron,
                        trial=test.trial)
    print("saved MOMENT predictions", flush=True)


if __name__ == "__main__":
    main()

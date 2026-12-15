"""Window transformer vs CASCADE on one split of the ground-truth neurons.

For one split (a cross-validation fold, a held-out dataset or a random split) this
  1. splits the neurons into train / val / test (work/<split>/, one link per .mat file),
  2. builds the training windows with CASCADE's own preprocessing (cached in work/),
  3. trains the bagging members of the transformer (results/models/transformer/), or loads them with --no_train,
  4. trains CASCADE on exactly the same training neurons (skipped if that model exists),
  5. scores both on the test neurons and saves the predictions to results/predictions/<tag>.npz.

    python -u models/window_transformer.py --fold 0 --split_seed 0 --max_windows 5000000     # reported run, fold 0
    python -u models/window_transformer.py --lodo DS09 --max_windows 5000000                  # leave DS09 out
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root: common, cascade2p
from types import SimpleNamespace
import numpy as np
import torch
from cascade2p import utils
from scipy.ndimage import gaussian_filter1d
import baseline_model
from common import EDGE as MIN_EDGE, FS, SMOOTHING, load_trials, noise_level

ALL = ["DS02-OGB1-2-m-V1", "DS03-Cal520-m-S1", "DS04-OGB1-zf-pDp",
       "DS05-Cal520-zf-pDp", "DS06-GCaMP6f-zf-aDp", "DS07-GCaMP6f-zf-dD", "DS08-GCaMP6f-zf-OB",
       "DS09-GCaMP6f-m-V1", "DS10-GCaMP6f-m-V1-neuropil-corrected",
       "DS11-GCaMP6f-m-V1-neuropil-corrected", "DS12-GCaMP6s-m-V1-neuropil-corrected",
       "DS13-GCaMP6s-m-V1-neuropil-corrected", "DS14-GCaMP6s-m-V1", "DS15-GCaMP6s-m-V1",
       "DS16-GCaMP6s-m-V1", "DS17-GCaMP5k-m-V1", "DS18-R-CaMP-m-CA3", "DS19-R-CaMP-m-S1",
       "DS20-jRCaMP1a-m-V1", "DS21-jGECO1a-m-V1",
       "DS28-XCaMPgf-m-V1", "DS29-GCaMP7f-m-V1", "DS30-GCaMP8f-m-V1",
       "DS31-GCaMP8m-m-V1", "DS32-GCaMP8s-m-V1"]

# neurons held out (fraction of the .mat files of each dataset); everything else is training
TEST_FRAC = {ds: 0.25 for ds in ["DS09", "DS10", "DS11", "DS12", "DS13", "DS14", "DS15", "DS16",
                                  "DS30", "DS31", "DS32"]}       # all GCaMP6 V1 + all GCaMP8
VAL_FRAC = {"DS11": 0.10, "DS13": 0.10, "DS30": 0.10, "DS31": 0.10}   # GCaMP6f, 6s, 8f, 8m
N_FOLDS = 4
NOISE_LEVELS = range(2, 8)              # training noise levels, as CASCADE
CASCADE_SAMPLES = 15e6                  # CASCADE's balancing: ~15M samples per noise level, shared by the datasets
CASCADE_FOLDER = "results/models/cascade"
TRANSFORMER_FOLDER = "results/models/transformer"
BATCH = 1024
# Noise level (common.noise_level) of Gaussian noise with std sigma: median |x_t - x_{t-1}| = 0.954 sigma,
# divided by sqrt(7.5 Hz), times 100 -> 34.8 sigma. Used to update the noise input after the augmentation.
NOISE_PER_STD = 34.8


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_seed", type=int, default=0, help="seed of the neuron split (train / val / test)")
    parser.add_argument("--fold", type=int, default=None, choices=[0, 1, 2, 3],
                        help="4-fold cross-validation: test = fold k of the GCaMP6/8 neurons (same shuffle for all folds)")
    parser.add_argument("--lodo", default=None,
                        help="leave one dataset out: test = all neurons of this dataset, which is removed "
                             "from training and validation; train = all other datasets")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--d", type=int, default=64, help="token size (d_model)")
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--members", type=int, default=5, help="models in the bagging ensemble (bootstrap batches)")
    parser.add_argument("--window", type=int, default=16, help="frames per window")
    parser.add_argument("--max_windows", type=int, default=0,
                        help="training windows kept per noise level after the per-dataset balancing, a random subset, "
                             "as CASCADE's maximum_traces (5000000 = CASCADE's default, the reported runs); "
                             "0 = keep all")
    parser.add_argument("--use_members", type=int, default=None,
                        help="with --no_train: average only the first K saved members")
    parser.add_argument("--no_train", action="store_true", help="load the saved model instead of training")
    args = parser.parse_args()
    if args.lodo is not None and args.fold is not None:
        parser.error("--lodo and --fold are alternatives")
    if args.lodo is not None and not any(ds.startswith(args.lodo) for ds in ALL):
        parser.error(f"--lodo {args.lodo}: unknown dataset")
    return args


def run_names(args):
    """Names of the split, the run and the files they write."""
    split_name = (f"fold{args.fold}_seed{args.split_seed}" if args.fold is not None else
                  f"lodo_{args.lodo}_seed{args.split_seed}" if args.lodo is not None else
                  f"split_seed{args.split_seed}")
    short = split_name.replace("split_seed", "split")      # split1 for normal runs, fold0_seed0 for CV
    cap = f"_cap{args.max_windows // 1000000}M" if args.max_windows else ""
    tag = f"{short}_bag{args.members}{cap}_w{args.window}_seed{args.seed}_d{args.d}_l{args.layers}"
    return SimpleNamespace(
        split=f"work/{split_name}",
        tag=tag,
        model_path=f"{TRANSFORMER_FOLDER}/{tag}.pt",
        cache=f"work/window_trainset_{short}{cap}_w{args.window}.npz",
        cascade_model=f"cascade_{split_name}")     # trained on exactly the same neurons as the transformer


# ---------------- split by neuron ----------------

def make_split(split_dir, seed, fold=None, lodo=None):
    """Hold out a seeded random fraction of the neurons (.mat files) of the val / test datasets.
    Writes the lists to <split_dir>/split.json and builds <split_dir>/{train,val,test}/<dataset>/ with one link
    per file, so CASCADE and the transformer read exactly the same neurons."""
    path = f"{split_dir}/split.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    rng = np.random.default_rng(seed)
    split = {"train": {}, "val": {}, "test": {}}
    for ds in ALL:
        files = sorted(os.path.basename(p) for p in glob.glob(f"data/raw/{ds}/*.mat"))
        if not files:
            raise FileNotFoundError(f"no .mat files in data/raw/{ds}")
        files = list(rng.permutation(files))
        if lodo is not None:                                # leave one dataset out: all of it, and only it, is test
            if ds[:4] == lodo[:4]:
                split["test"][ds] = sorted(files)
                continue
            test_files = []
        elif fold is not None and ds[:4] in TEST_FRAC:      # k-fold: test = k-th quarter of the shuffled neurons
            test_files = list(np.array_split(np.array(files), N_FOLDS)[fold])
        else:
            n_test = max(1, round(TEST_FRAC[ds[:4]] * len(files))) if ds[:4] in TEST_FRAC else 0
            test_files = files[:n_test]
        rest = [f for f in files if f not in test_files]
        n_val = max(1, round(VAL_FRAC[ds[:4]] * len(files))) if ds[:4] in VAL_FRAC else 0
        if test_files:
            split["test"][ds] = sorted(test_files)
        if n_val:
            split["val"][ds] = sorted(rest[:n_val])
        split["train"][ds] = sorted(rest[n_val:])
    for part, datasets in split.items():
        for ds, files in datasets.items():
            os.makedirs(f"{split_dir}/{part}/{ds}", exist_ok=True)
            for name in files:
                link = f"{split_dir}/{part}/{ds}/{name}"
                if not os.path.exists(link):
                    os.symlink(os.path.abspath(f"data/raw/{ds}/{name}"), link)
    with open(path, "w") as f:
        json.dump(split, f, indent=1)
    return split


# ---------------- training data (CASCADE's own preprocessing) ----------------

def cascade_preprocess(folder, level, per_dataset, win, before_frac=0.5):
    """Training windows of one dataset at one noise level, so every window keeps its dataset label. CASCADE
    permutes and keeps the first `per_dataset` samples, which gives the same balancing as one call on all
    datasets."""
    try:
        X, Y = utils.preprocess_groundtruth_artificial_noise_balanced(
            [folder], before_frac, win, 1 - before_frac, level, FS, SMOOTHING * FS, verbose=0,
            maximum_traces=per_dataset)
    except Exception as e:                      # e.g. no recording quiet enough for this noise level
        print(f"  {os.path.basename(folder)[:4]} noise {level}: no data ({e})", flush=True)
        return np.zeros((0, win), np.float32), np.zeros(0, np.float32)
    return X.reshape(len(X), -1).astype(np.float32), Y.reshape(-1).astype(np.float32)


def cascade_training_set(folders, per_dataset, max_windows, win):
    """Windows, targets, noise level and dataset index of all training windows, noise level by noise level.
    With max_windows, a random subset of that many windows is kept per level (CASCADE's last step)."""
    Xs, Ys, Ns, Ds = [], [], [], []
    for level in NOISE_LEVELS:
        parts = [cascade_preprocess(folder, level, per_dataset, win) for folder in folders]
        X = np.concatenate([x for x, _ in parts])
        Y = np.concatenate([y for _, y in parts])
        D = np.concatenate([np.full(len(y), d, dtype=np.int16) for d, (_, y) in enumerate(parts)])
        del parts
        if max_windows and len(Y) > max_windows:
            keep = np.sort(np.random.permutation(len(Y))[:max_windows])
            X, Y, D = X[keep], Y[keep], D[keep]
        Xs.append(X)
        Ys.append(Y)
        Ns.append(np.full(len(Y), level, dtype=np.float32))
        Ds.append(D)
        print(f"  noise level {level}: {len(Y)} windows", flush=True)
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ns), np.concatenate(Ds)


def load_training_set(cache, folders, per_dataset, max_windows, win):
    """The training set from the cache in work/, built (and cached, if there is room) when missing."""
    if os.path.exists(cache):
        data = np.load(cache)
        return data["X"], data["Y"], data["noise"], data["ds"]
    X, Y, noise, ds = cascade_training_set(folders, per_dataset, max_windows, win)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    try:
        np.savez(cache, X=X, Y=Y, noise=noise, ds=ds)
    except OSError as e:                        # the cache is optional
        print(f'  cache not saved ({e})', flush=True)
        if os.path.exists(cache):
            os.remove(cache)
    return X, Y, noise, ds


# ---------------- CASCADE trained on the same neurons ----------------

def train_cascade(names, train_datasets, seed):
    """Upstream CASCADE on exactly the transformer's training neurons; skipped if it already exists."""
    if os.path.exists(os.path.join(CASCADE_FOLDER, names.cascade_model)):
        print("reusing CASCADE model", names.cascade_model, flush=True)
        return
    cfg = dict(baseline_model.OGB_ZF_7P5HZ, model_name=names.cascade_model, training_datasets=train_datasets)
    print("training CASCADE on", f"{names.split}/train", flush=True)
    baseline_model.train(cfg, f"{names.split}/train", model_folder=CASCADE_FOLDER, overwrite=False, seed=seed)


# ---------------- model ----------------

def sinusoidal(length, d):
    pos = torch.arange(length).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d, 2) * (-np.log(10000.0) / d))
    pe = torch.zeros(length, d)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe.unsqueeze(0)


class WindowTransformer(torch.nn.Module):
    """Reads `length` frames of dF/F around frame t (plus the noise level of the trace as an extra token) and
    predicts the spike rate at t."""

    def __init__(self, length, d=64, heads=8, layers=3):
        super().__init__()
        self.length = length
        self.embed = torch.nn.Sequential(
            torch.nn.Conv1d(1, d, kernel_size=5, padding=2),
            torch.nn.GELU(),
            torch.nn.Conv1d(d, d, kernel_size=5, padding=2))
        self.noise_proj = torch.nn.Linear(1, d)
        self.register_buffer("pos_emb", sinusoidal(length, d))
        layer = torch.nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.2, batch_first=True,
                                                 norm_first=True, activation="gelu")
        self.encoder = torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = torch.nn.Linear(d, 1)
        torch.nn.init.constant_(self.head.bias, 0.1)      # start above 0 so ReLU passes gradients
        self.center = 1 + length // 2       # +1: the noise token comes first

    def forward(self, window, noise):
        x = self.embed(window.unsqueeze(1)).transpose(1, 2)
        x = x + self.pos_emb
        noise_token = self.noise_proj(noise.unsqueeze(-1)).unsqueeze(1)
        x = self.encoder(torch.cat([noise_token, x], dim=1))
        out = self.head(x[:, self.center]).squeeze(-1)
        if self.training:                   # leaky in training: negatives keep a small gradient
            return torch.nn.functional.leaky_relu(out, 0.01)
        return torch.relu(out)              # exact zeros at prediction


def new_model(args):
    return WindowTransformer(args.window, d=args.d, layers=args.layers).cuda()


def train_member(args, X, Y, noise, steps, val, edge, batch_size=BATCH, patience=1, check_every=900,
                 ema_decay=0.996):
    """One bagging member: batches drawn with replacement from all training windows. Returns the averaged model
    with the best validation correlation, or None if its predictions became constant."""
    model = new_model(args)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05, fused=True)
    # running average of the weights: smoother, generalizes better; used for validation and prediction
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema_decay))

    best_corr, best_state, prev_corr, drops = -1.0, None, -1.0, 0
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for step in range(steps):
            idx = torch.randint(0, len(X), (batch_size,), device="cuda")             # with replacement
            gain = torch.empty(len(idx), 1, device="cuda").uniform_(0.6, 1.6)     # random amplitude
            offset = torch.empty(len(idx), 1, device="cuda").uniform_(-0.1, 0.1)  # random baseline
            sigma = torch.empty(len(idx), 1, device="cuda").uniform_(0, 0.05)     # extra noise std
            x = X[idx] * gain + offset + sigma * torch.randn_like(X[idx])
            n = torch.sqrt((noise[idx] * gain.squeeze(1)) ** 2 + (NOISE_PER_STD * sigma.squeeze(1)) ** 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.mse_loss(model(x, n), Y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update_parameters(model)
            losses.append(loss.item())

            if (step + 1) % check_every == 0:   # validate the averaged model
                corr = score(ema.module, val, edge)
                if not np.isfinite(corr):
                    print('  dead member: constant predictions, dropped', flush=True)
                    return None
                print(f"  epoch {epoch} step {step + 1}/{steps}: loss {np.mean(losses[-check_every:]):.4f}  "
                      f"val corr {corr:.4f}", flush=True)
                if corr > best_corr:
                    best_corr = corr
                    best_state = {k: v.clone() for k, v in ema.module.state_dict().items()}
                drops = drops + 1 if corr < prev_corr else 0
                prev_corr = corr
                if drops >= patience:
                    break
        if drops >= patience:
            break

    if best_state is None:                      # too few steps for any check: use the average as is
        best_state = ema.module.state_dict()
    model.load_state_dict(best_state)
    print(f"  best val corr {best_corr:.4f}", flush=True)
    return model


def train_members(args, names, X, Y, noise, val, edge):
    """All bagging members, each saved to <model_path>_m<k>.pt. A dead member stays as None in the list, so the
    list index is the file index."""
    Xg, Yg, Ng = (torch.as_tensor(a, dtype=torch.float32, device="cuda") for a in (X, Y, noise))
    steps = (len(Xg) + BATCH - 1) // BATCH        # same number of steps for every member
    models = []
    for k in range(args.members):
        torch.manual_seed(args.seed * 100 + k)
        print(f"--- member {k}", flush=True)
        m = train_member(args, Xg, Yg, Ng, steps, val, edge)
        if m is not None:
            torch.save(m.state_dict(), names.model_path.replace(".pt", f"_m{k}.pt"))
        models.append(m)
    return models


def load_members(args, names):
    """The saved members (the first --use_members); None for a dead member that was dropped in training."""
    models = []
    for k in range(args.use_members or args.members):
        path = names.model_path.replace(".pt", f"_m{k}.pt")
        if not os.path.exists(path):
            models.append(None)
            continue
        m = new_model(args)
        m.load_state_dict(torch.load(path))
        models.append(m)
    return models


# ---------------- real recordings for validation and testing ----------------

def load_recordings(folders, edge, win):
    """(neuron, dataset, dff, target, counts) for every trial; target = counts smoothed with a Gaussian."""
    return [(name, ds, dff, gaussian_filter1d(counts.astype(float), SMOOTHING * FS), counts)
            for folder in folders for name, ds, dff, counts in load_trials(folder, edge, win)]


def windows(trace, size):
    """One window of `size` frames centred on every frame of the trace (zero padded at the ends)."""
    half = size // 2
    padded = np.pad(trace, (half, size - half - 1))
    return np.lib.stride_tricks.sliding_window_view(padded, size)


def predict_transformer(model, trace):
    X = torch.tensor(np.ascontiguousarray(windows(trace, model.length))).float().cuda()
    noise = torch.full((len(X),), noise_level(trace)).float().cuda()
    model.eval()
    with torch.no_grad():
        return model(X, noise).float().cpu().numpy()


def per_neuron_correlation(names, preds, targets):
    """Mean over neurons of the correlation, spike-free neurons skipped. Each neuron has equal weight so neurons
    with more trials don't dominate."""
    scores = []
    for name in sorted(set(names)):
        idx = [i for i, n in enumerate(names) if n == name]
        p = np.concatenate([preds[i] for i in idx])
        g = np.concatenate([targets[i] for i in idx])
        if g.std() > 0:
            scores.append(np.corrcoef(p, g)[0, 1])
    return np.nanmean(scores)


def trim(a, edge):
    return a[edge:-edge]


def score(model, recs, edge):
    names, _, dffs, targets, _ = zip(*recs)
    preds = [trim(predict_transformer(model, d), edge) for d in dffs]
    return per_neuron_correlation(names, preds, [trim(t, edge) for t in targets])


def report(label, idx, names, targets, predictions):
    """Correlation per neuron, MSE and predicted spikes on spike-free trials of every model, on the trials idx."""
    sub = lambda a: [a[i] for i in idx]
    gt = np.concatenate(sub(targets))
    print(f"--- {label}: {len(set(sub(names)))} neurons, {len(idx)} trials")
    nospikes = [i for i in idx if targets[i].sum() == 0]
    for name, preds in predictions.items():
        corr = per_neuron_correlation(sub(names), sub(preds), sub(targets))
        mse = np.mean((np.concatenate(sub(preds)) - gt) ** 2)
        fs = np.mean([preds[i].sum() for i in nospikes]) if nospikes else float("nan")
        print(f"  {name:30s} corr {corr:.4f}  MSE {mse:.4f}  spikes on {len(nospikes)} spike-free trials {fs:.2f}")


# ---------------- run ----------------

def main():
    args = parse_args()
    names = run_names(args)
    win, edge = args.window, max(MIN_EDGE, args.window // 2)      # frames cut from each end
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)               # the training windows below are drawn with np.random
    torch.backends.cudnn.deterministic = True       # same convolution algorithms in every run
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    print(f"run {names.tag} | val {list(VAL_FRAC)} | test {list(TEST_FRAC)}", flush=True)

    split = make_split(names.split, args.split_seed, args.fold, args.lodo)
    train_datasets = [ds for ds in ALL if ds in split["train"]]       # all 25, or 24 with --lodo
    for part in ("train", "val", "test"):
        print(part, {ds[:4]: len(f) for ds, f in split[part].items()}, flush=True)

    # 1. train or load
    os.makedirs(TRANSFORMER_FOLDER, exist_ok=True)
    val_recs = load_recordings([f"{names.split}/val/{ds}" for ds in split["val"]], edge, win)
    if args.no_train:
        models = load_members(args, names)
    else:
        X, Y, noise, _ = load_training_set(names.cache, [f"{names.split}/train/{ds}" for ds in train_datasets],
                                           int(CASCADE_SAMPLES / len(train_datasets)), args.max_windows, win)
        print(X.shape, Y.shape, noise.shape, flush=True)
        models = train_members(args, names, X, Y, noise, val_recs, edge)
        del X, Y, noise                         # free RAM before CASCADE trains
        torch.cuda.empty_cache()                # give GPU memory back for TensorFlow
    print(f"{sum(m is not None for m in models)}/{len(models)} members alive", flush=True)

    # 2. test: transformer (average of the members) vs CASCADE trained on the same neurons
    test_names, dss, dffs, targets, _ = zip(*load_recordings([f"{names.split}/test/{ds}" for ds in split["test"]],
                                                             edge, win))
    targets = [trim(t, edge) for t in targets]
    member_preds = [[trim(predict_transformer(m, d), edge) for d in dffs] if m is not None else None
                    for m in models]
    transformer = [np.mean([mp[i] for mp in member_preds if mp is not None], axis=0) for i in range(len(dffs))]
    for k, mp in enumerate(member_preds):
        if mp is not None:
            print(f"member {k}: correlation per neuron", per_neuron_correlation(test_names, mp, targets), flush=True)

    train_cascade(names, train_datasets, args.seed)
    c_out = baseline_model.predict_many(names.cascade_model, [np.atleast_2d(d) for d in dffs], CASCADE_FOLDER)
    cascade = [trim(np.nan_to_num(np.asarray(o[0], dtype=float)), edge) for o in c_out]

    print("run", names.tag)
    predictions = {"transformer (average)": transformer, "CASCADE": cascade}
    for ds in sorted(set(dss)):
        report(ds, [i for i, d in enumerate(dss) if d == ds], test_names, targets, predictions)
    report("all test neurons", list(range(len(dss))), test_names, targets, predictions)

    # 3. save the predictions for the analyses (analysis.py)
    os.makedirs("results/predictions", exist_ok=True)
    trial = np.concatenate([np.full(len(t), i) for i, t in enumerate(targets)])
    np.savez_compressed(f"results/predictions/{names.tag}.npz",
                        trial=trial,                                                         # trial index of every frame
                        neuron=np.array(test_names)[trial], dataset=np.array(dss)[trial],
                        noise_level=np.array([noise_level(d) for d in dffs])[trial],
                        dff=np.concatenate([trim(d, edge) for d in dffs]),
                        target=np.concatenate(targets),
                        transformer=np.concatenate(transformer),
                        cascade=np.concatenate(cascade))
    print("saved predictions to", f"results/predictions/{names.tag}.npz")


if __name__ == "__main__":
    main()

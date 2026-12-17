"""Train and evaluate the WindowTransformer models against CASCADE on one neuron split.
Supports random splits, k-fold CV, and leave-one-dataset-out. Creates
train/val/test symlinks in 'work/', prepares CASCADE-preprocessed windows,
trains (or loads) both the transformer ensemble and a matched CASCADE model, and
saves test predictions to 'results/predictions/'.

Usage:
    python -u models/window_transformer.py --fold 0 --split_seed 0 --max_windows 5000000
    python -u models/window_transformer.py --lodo DS09 --max_windows 5000000
"""
import argparse
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root, for 'models', 'common' and 'cascade2p'
from models import baseline_model
from cascade2p import utils
from common import EDGE as MIN_EDGE, FS, SMOOTHING, load_trials, neuron_scores, noise_level

# All 25 ground-truth datasets
ALL = [
    "DS02-OGB1-2-m-V1", "DS03-Cal520-m-S1", "DS04-OGB1-zf-pDp", "DS05-Cal520-zf-pDp",
    "DS06-GCaMP6f-zf-aDp", "DS07-GCaMP6f-zf-dD", "DS08-GCaMP6f-zf-OB", "DS09-GCaMP6f-m-V1",
    "DS10-GCaMP6f-m-V1-neuropil-corrected", "DS11-GCaMP6f-m-V1-neuropil-corrected",
    "DS12-GCaMP6s-m-V1-neuropil-corrected", "DS13-GCaMP6s-m-V1-neuropil-corrected",
    "DS14-GCaMP6s-m-V1", "DS15-GCaMP6s-m-V1", "DS16-GCaMP6s-m-V1", "DS17-GCaMP5k-m-V1",
    "DS18-R-CaMP-m-CA3", "DS19-R-CaMP-m-S1", "DS20-jRCaMP1a-m-V1", "DS21-jGECO1a-m-V1",
    "DS28-XCaMPgf-m-V1", "DS29-GCaMP7f-m-V1", "DS30-GCaMP8f-m-V1", "DS31-GCaMP8m-m-V1",
    "DS32-GCaMP8s-m-V1",
]

# Held-out neuron fractions per dataset (GCaMP6 V1 + GCaMP8), remaining neurons go to train
TEST_FRAC = {ds: 0.25 for ds in ["DS09", "DS10", "DS11", "DS12", "DS13", "DS14", "DS15", "DS16",
                                  "DS30", "DS31", "DS32"]}
VAL_FRAC = {"DS11": 0.10, "DS13": 0.10, "DS30": 0.10, "DS31": 0.10}   # GCaMP6f, 6s, 8f, 8m
N_FOLDS = 4
NOISE_LEVELS = range(2, 8)              # CASCADE training noise levels
CASCADE_SAMPLES = 15e6                  # samples per noise level, split evenly across datasets
CASCADE_FOLDER = "results/models/cascade"
TRANSFORMER_FOLDER = "results/models/transformer"
BATCH = 1024
NOISE_PER_STD = 34.8                    # Gaussian std to CASCADE noise level at 7.5 Hz
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"     # CPU works for prediction (--no_train); training needs a GPU


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_seed", type=int, default=0, help="seed of the neuron split (train / val / test)")
    parser.add_argument("--fold", type=int, default=None, choices=[0, 1, 2, 3],
                        help="4-fold cross-validation: test = fold k of the GCaMP6/8 neurons (same shuffle for all folds)")
    parser.add_argument("--lodo", default=None,
                        help="leave one dataset out: use this dataset as the test set and train on the rest")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--d", type=int, default=64, help="token size (d_model)")
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--members", type=int, default=5, help="models in the bagging ensemble (bootstrap batches)")
    parser.add_argument("--window", type=int, default=16, help="frames per window")
    parser.add_argument("--max_windows", type=int, default=0,
                        help="max training windows kept per noise level, randomly subsampled (0 = keep all)")
    parser.add_argument("--no_train", action="store_true", help="load the saved model instead of training")
    args = parser.parse_args()

    if args.lodo is not None and args.fold is not None:
        parser.error("--lodo and --fold are alternatives")
    if args.lodo is not None and not any(ds.startswith(args.lodo) for ds in ALL):
        parser.error(f"--lodo {args.lodo}: unknown dataset")
    return args


def run_names(args):
    """Build the identifiers and output file paths for this run."""
    if args.fold is not None:
        split_name = f"fold{args.fold}_seed{args.split_seed}"
    elif args.lodo is not None:
        split_name = f"lodo_{args.lodo}_seed{args.split_seed}"
    else:
        split_name = f"split_seed{args.split_seed}"
    short = split_name.replace("split_seed", "split")

    cap = ""
    if args.max_windows:
        cap = f"_cap{args.max_windows // 1000000}M"
    tag = f"{short}_bag{args.members}{cap}_w{args.window}_seed{args.seed}_d{args.d}_l{args.layers}"

    return SimpleNamespace(
        split=f"work/{split_name}",
        tag=tag,
        model_path=f"{TRANSFORMER_FOLDER}/{tag}.pt",
        cache=f"work/window_trainset_{short}{cap}_w{args.window}.npz",
        cascade_model=f"cascade_{split_name}")     # CASCADE model trained on the same split


def make_split(split_dir, seed, fold=None, lodo=None):
    """Create (or load) a train/val/test split of neuron .mat files under 'split_dir'.
    Saves the partition to 'split.json' and creates links under 'train/',
    'val/', and 'test/' so both models read the exact same neurons.
    """
    path = f"{split_dir}/split.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    rng = np.random.default_rng(seed)
    split = {"train": {}, "val": {}, "test": {}}
    for ds in ALL:
        prefix = ds[:4]
        paths = glob.glob(f"data/raw/{ds}/*.mat")
        files = sorted(os.path.basename(p) for p in paths)
        if not files:
            raise FileNotFoundError(f"no .mat files in data/raw/{ds}")
        files = list(rng.permutation(files))

        if lodo is not None:
            # LODO: the whole dataset is the test set
            if prefix == lodo[:4]:
                split["test"][ds] = sorted(files)
                continue
            test_files = []
        elif fold is not None and prefix in TEST_FRAC:
            folds = np.array_split(np.array(files), N_FOLDS)
            test_files = list(folds[fold])
        else:
            n_test = 0
            if prefix in TEST_FRAC:
                n_test = max(1, round(TEST_FRAC[prefix] * len(files)))
            test_files = files[:n_test]

        rest = [f for f in files if f not in test_files]
        n_val = 0
        if prefix in VAL_FRAC:
            n_val = max(1, round(VAL_FRAC[prefix] * len(files)))

        if test_files:
            split["test"][ds] = sorted(test_files)
        if n_val:
            split["val"][ds] = sorted(rest[:n_val])
        split["train"][ds] = sorted(rest[n_val:])

    link_split(split, split_dir)
    with open(path, "w") as f:
        json.dump(split, f, indent=1)
    return split


def link_split(split, split_dir):
    """Link the neuron files of 'split' into 'split_dir/<part>/<dataset>/' and return the folders per part."""
    folders = {}
    for part, datasets in split.items():
        folders[part] = []
        for ds, files in datasets.items():
            folder = f"{split_dir}/{part}/{ds}"
            os.makedirs(folder, exist_ok=True)
            folders[part].append(folder)

            for name in files:
                link = f"{folder}/{name}"
                if os.path.exists(link):
                    continue
                src = os.path.abspath(f"data/raw/{ds}/{name}")
                if not os.path.exists(src):
                    raise FileNotFoundError(f"missing ground-truth file {src}")
                if os.name == "nt":                 # symlinks need admin rights on Windows: use a hard link
                    os.link(src, link)
                else:
                    os.symlink(src, link)
    return folders


def check_split(split, fold, split_seed=0):
    """Stop if a rebuilt CV split differs from the one of the reported run (e.g. the upstream data changed)."""
    saved = f"results/splits/fold{fold}_seed{split_seed}.json"
    if not os.path.exists(saved):
        return
    with open(saved) as f:
        reference = json.load(f)
    if split != reference:
        raise ValueError(f"fold {fold}: split differs from {saved}; check data/raw/ against the CASCADE commit")


def seed_everything(seed):
    """Seed PyTorch and NumPy and select deterministic cuDNN kernels."""
    torch.manual_seed(seed)
    np.random.seed(seed)                        # used by window subsampling
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")


def cascade_preprocess(folder, level, per_dataset, win, before_frac=0.5):
    """Extract up to 'per_dataset' training windows for one dataset at one noise level."""
    try:
        X, Y = utils.preprocess_groundtruth_artificial_noise_balanced(
            [folder], before_frac, win, 1 - before_frac, level, FS, SMOOTHING * FS,
            verbose=0, maximum_traces=per_dataset)
        X = X.reshape(len(X), -1).astype(np.float32)
        Y = Y.reshape(-1).astype(np.float32)
        return X, Y
    except Exception as e:      # empty output is caught by the coverage check in cascade_training_set
        print(f"  {os.path.basename(folder)[:4]} noise {level}: no data ({e})", flush=True)
        return np.zeros((0, win), np.float32), np.zeros(0, np.float32)


def cascade_training_set(folders, per_dataset, max_windows, win):
    """Build training windows, targets, noise levels, and dataset indices across all noise levels.
    If 'max_windows' is set, keeps a random subset of that size per noise level.
    """
    X_levels, Y_levels, noise_levels, ds_levels = [], [], [], []
    for level in NOISE_LEVELS:
        parts = [cascade_preprocess(folder, level, per_dataset, win) for folder in folders]
        X = np.concatenate([x for x, _ in parts])
        Y = np.concatenate([y for _, y in parts])
        ds_idx = []
        for i, (_, y) in enumerate(parts):
            ds_idx.append(np.full(len(y), i, dtype=np.int16))
        D = np.concatenate(ds_idx)
        del parts

        if max_windows and len(Y) > max_windows:
            keep = np.sort(np.random.permutation(len(Y))[:max_windows])
            X, Y, D = X[keep], Y[keep], D[keep]

        X_levels.append(X)
        Y_levels.append(Y)
        noise_levels.append(np.full(len(Y), level, dtype=np.float32))
        ds_levels.append(D)
        print(f"  noise level {level}: {len(Y)} windows", flush=True)

    X = np.concatenate(X_levels)
    Y = np.concatenate(Y_levels)
    N = np.concatenate(noise_levels)
    D = np.concatenate(ds_levels)

    missing = []
    for i, folder in enumerate(folders):
        if not (D == i).any():
            missing.append(os.path.basename(folder))
    empty = [level for level, y in zip(NOISE_LEVELS, Y_levels) if not len(y)]
    if missing or empty:
        raise RuntimeError(f"no training windows for datasets {missing} / noise levels {empty}; see the log above")
    return X, Y, N, D


def load_training_set(cache, folders, per_dataset, max_windows, win):
    """Load the training set from 'cache', or build and save it if missing."""
    if os.path.exists(cache):
        data = np.load(cache)
        return data["X"], data["Y"], data["noise"], data["ds"]

    X, Y, noise, ds = cascade_training_set(folders, per_dataset, max_windows, win)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, X=X, Y=Y, noise=noise, ds=ds)
    return X, Y, noise, ds


def train_cascade(names, train_datasets, seed):
    """Train CASCADE on the same training neurons, skipping if already saved."""
    if os.path.exists(os.path.join(CASCADE_FOLDER, names.cascade_model)):
        print("reusing CASCADE model", names.cascade_model, flush=True)
        return
    cfg = dict(baseline_model.OGB_ZF_7P5HZ, model_name=names.cascade_model, training_datasets=train_datasets)
    print("training CASCADE on", f"{names.split}/train", flush=True)
    baseline_model.train(cfg, f"{names.split}/train", model_folder=CASCADE_FOLDER, seed=seed)


def sinusoidal(length, d):
    pos = torch.arange(length).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d, 2) * (-np.log(10000.0) / d))
    pe = torch.zeros(length, d)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe.unsqueeze(0)


class WindowTransformer(torch.nn.Module):
    """Predicts the spike rate at the center of a 'length' frame dF/F window, conditioned on trace noise."""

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
        torch.nn.init.constant_(self.head.bias, 0.1)      # positive start so the ReLU is not dead
        self.center = 1 + length // 2      # +1: the noise token comes first

    def forward(self, window, noise):
        x = self.embed(window.unsqueeze(1)).transpose(1, 2)
        x = x + self.pos_emb
        noise_token = self.noise_proj(noise.unsqueeze(-1)).unsqueeze(1)
        x = self.encoder(torch.cat([noise_token, x], dim=1))
        out = self.head(x[:, self.center]).squeeze(-1)
        if self.training:                   # leaky in training so negative outputs still get gradients
            return torch.nn.functional.leaky_relu(out, 0.01)
        return torch.relu(out)


def new_model(args):
    return WindowTransformer(args.window, d=args.d, layers=args.layers).to(DEVICE)


def train_member(args, X, Y, noise, steps, val, edge, batch_size=BATCH, patience=1, check_every=900,
                 ema_decay=0.996):
    """Train one bagged model on bootstrap batches with exponential moving average (EMA) weights and early stopping.
    Returns the best EMA model by validation correlation, or None if predictions collapse to a constant.
    """
    model = new_model(args)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05, fused=DEVICE == "cuda")
    ema_fn = torch.optim.swa_utils.get_ema_multi_avg_fn(ema_decay)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=ema_fn)

    best_corr = -1.0
    best_state = None
    prev_corr = -1.0
    drops = 0
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for step in range(steps):
            # bootstrap batch, augmented with a random gain, offset and Gaussian noise
            idx = torch.randint(0, len(X), (batch_size,), device=DEVICE)
            gain = torch.empty(len(idx), 1, device=DEVICE).uniform_(0.6, 1.6)
            offset = torch.empty(len(idx), 1, device=DEVICE).uniform_(-0.1, 0.1)
            sigma = torch.empty(len(idx), 1, device=DEVICE).uniform_(0, 0.05)
            batch = X[idx]
            x = batch * gain + offset + sigma * torch.randn_like(batch)
            # noise token of the augmented window
            g = gain.squeeze(1)
            s = sigma.squeeze(1)
            n = torch.sqrt((noise[idx] * g) ** 2 + (NOISE_PER_STD * s) ** 2)

            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                loss = torch.nn.functional.mse_loss(model(x, n), Y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update_parameters(model)
            losses.append(loss.item())

            if (step + 1) % check_every != 0:
                continue
            corr = score(ema.module, val, edge)
            if not np.isfinite(corr):
                print('  dead member: constant predictions, dropped', flush=True)
                return None
            mean_loss = np.mean(losses[-check_every:])
            print(f"  epoch {epoch} step {step + 1}/{steps}: loss {mean_loss:.4f}  val corr {corr:.4f}", flush=True)
            if corr > best_corr:
                best_corr = corr
                best_state = {k: v.clone() for k, v in ema.module.state_dict().items()}
            if corr < prev_corr:
                drops = drops + 1
            else:
                drops = 0
            prev_corr = corr
            if drops >= patience:
                break
        if drops >= patience:
            break

    if best_state is None:                     # no validation ran: keep the last EMA weights
        best_state = ema.module.state_dict()
    model.load_state_dict(best_state)
    print(f"  best val corr {best_corr:.4f}", flush=True)
    return model


def train_members(args, names, X, Y, noise, val, edge):
    """Train and save all bagged models, keeping None for dropped members to preserve indices."""
    X_t = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    Y_t = torch.as_tensor(Y, dtype=torch.float32, device=DEVICE)
    noise_t = torch.as_tensor(noise, dtype=torch.float32, device=DEVICE)
    steps = (len(X_t) + BATCH - 1) // BATCH        # one epoch of bootstrap batches

    models = []
    for k in range(args.members):
        torch.manual_seed(args.seed * 100 + k)
        print(f"--- member {k}", flush=True)
        model = train_member(args, X_t, Y_t, noise_t, steps, val, edge)
        if model is not None:
            torch.save(model.state_dict(), names.model_path.replace(".pt", f"_m{k}.pt"))
        models.append(model)
    return models


def load_members(args, names):
    """Load saved bagged models, returning None for any missing file."""
    models = []
    for k in range(args.members):
        path = names.model_path.replace(".pt", f"_m{k}.pt")
        if not os.path.exists(path):
            models.append(None)
            continue
        model = new_model(args)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        models.append(model)
    return models


def load_recordings(folders, edge, win):
    """Load (neuron, dataset, dff, target, counts) trials, with Gaussian-smoothed counts as targets."""
    recordings = []
    for folder in folders:
        for name, ds, dff, counts in load_trials(folder, edge, win):
            target = gaussian_filter1d(counts.astype(float), SMOOTHING * FS)
            recordings.append((name, ds, dff, target, counts))
    return recordings


def windows(trace, size):
    """Extract a zero-padded sliding window of 'size' frames centered on each frame of 'trace'."""
    half = size // 2
    padded = np.pad(trace, (half, size - half - 1))
    return np.lib.stride_tricks.sliding_window_view(padded, size)


def predict_transformer(model, trace):
    X = np.ascontiguousarray(windows(trace, model.length))
    X = torch.tensor(X).float().to(DEVICE)
    noise = torch.full((len(X),), noise_level(trace)).float().to(DEVICE)
    model.eval()
    with torch.no_grad():
        return model(X, noise).float().cpu().numpy()


def per_neuron_correlation(names, preds, targets):
    """Compute mean per-neuron correlation (equal weight per neuron, skipping spike-free neurons)."""
    neuron = np.concatenate([np.repeat(name, len(p)) for name, p in zip(names, preds)])
    scores = neuron_scores(neuron, np.concatenate(targets), np.concatenate(preds))
    return np.nanmean(list(scores.values()))


def trim(a, edge):
    return a[edge:-edge]


def score(model, recs, edge):
    names, _, dffs, targets, _ = zip(*recs)
    preds = [trim(predict_transformer(model, dff), edge) for dff in dffs]
    targets = [trim(t, edge) for t in targets]
    return per_neuron_correlation(names, preds, targets)


def report(label, idx, names, targets, predictions):
    """Print correlation, MSE, and predicted spikes on spike-free trials for each model."""
    names = [names[i] for i in idx]
    gt = [targets[i] for i in idx]
    print(f"--- {label}: {len(set(names))} neurons, {len(idx)} trials")
    silent = [i for i in idx if targets[i].sum() == 0]

    for model, preds in predictions.items():
        sel = [preds[i] for i in idx]
        corr = per_neuron_correlation(names, sel, gt)
        mse = np.mean((np.concatenate(sel) - np.concatenate(gt)) ** 2)
        if silent:
            false_spikes = np.mean([preds[i].sum() for i in silent])
        else:
            false_spikes = float("nan")
        print(f"  {model:30s} corr {corr:.4f}  MSE {mse:.4f}  "
              f"spikes on {len(silent)} spike-free trials {false_spikes:.2f}")


def main():
    args = parse_args()
    names = run_names(args)
    win = args.window
    edge = max(MIN_EDGE, args.window // 2)      # frames trimmed from each end
    seed_everything(args.seed)
    print(f"run {names.tag} | val {list(VAL_FRAC)} | test {list(TEST_FRAC)}", flush=True)

    split = make_split(names.split, args.split_seed, args.fold, args.lodo)
    if args.fold is not None:
        check_split(split, args.fold, args.split_seed)
    train_datasets = [ds for ds in ALL if ds in split["train"]]       # all 25, or 24 with --lodo
    for part in ("train", "val", "test"):
        sizes = {ds[:4]: len(files) for ds, files in split[part].items()}
        print(part, sizes, flush=True)

    os.makedirs(TRANSFORMER_FOLDER, exist_ok=True)
    val_folders = [f"{names.split}/val/{ds}" for ds in split["val"]]
    val_recs = load_recordings(val_folders, edge, win)
    if args.no_train:
        models = load_members(args, names)
    else:
        train_folders = [f"{names.split}/train/{ds}" for ds in train_datasets]
        per_dataset = int(CASCADE_SAMPLES / len(train_datasets))
        X, Y, noise, _ = load_training_set(names.cache, train_folders, per_dataset, args.max_windows, win)
        models = train_members(args, names, X, Y, noise, val_recs, edge)
        del X, Y, noise                         # free RAM before CASCADE trains
        torch.cuda.empty_cache()                # release GPU memory for TensorFlow
    n_alive = sum(m is not None for m in models)
    print(f"{n_alive}/{len(models)} members alive", flush=True)

    # test predictions, averaged over the members that survived
    test_folders = [f"{names.split}/test/{ds}" for ds in split["test"]]
    test_names, datasets, dffs, targets, _ = zip(*load_recordings(test_folders, edge, win))
    targets = [trim(t, edge) for t in targets]

    member_preds = []
    for model in models:
        if model is None:
            member_preds.append(None)
        else:
            member_preds.append([trim(predict_transformer(model, dff), edge) for dff in dffs])

    transformer = []
    for i in range(len(dffs)):
        trial_preds = [preds[i] for preds in member_preds if preds is not None]
        transformer.append(np.mean(trial_preds, axis=0))

    for k, preds in enumerate(member_preds):
        if preds is not None:
            corr = per_neuron_correlation(test_names, preds, targets)
            print(f"member {k}: correlation per neuron", corr, flush=True)

    train_cascade(names, train_datasets, args.seed)
    traces = [np.atleast_2d(dff) for dff in dffs]
    outputs = baseline_model.predict_many(names.cascade_model, traces, CASCADE_FOLDER)
    cascade = []
    for res in outputs:
        pred = np.nan_to_num(np.asarray(res[0], dtype=float))
        cascade.append(trim(pred, edge))

    print("run", names.tag)
    predictions = {"transformer (average)": transformer, "CASCADE": cascade}
    for ds in sorted(set(datasets)):
        idx = [i for i, d in enumerate(datasets) if d == ds]
        report(ds, idx, test_names, targets, predictions)
    report("all test neurons", list(range(len(datasets))), test_names, targets, predictions)

    # frame-level test predictions, read by analysis/
    os.makedirs("results/predictions", exist_ok=True)
    out = f"results/predictions/{names.tag}.npz"
    trial = np.concatenate([np.full(len(t), i) for i, t in enumerate(targets)])
    levels = np.array([noise_level(dff) for dff in dffs])
    np.savez_compressed(out,
                        trial=trial,
                        neuron=np.array(test_names)[trial],
                        dataset=np.array(datasets)[trial],
                        noise_level=levels[trial],
                        dff=np.concatenate([trim(dff, edge) for dff in dffs]),
                        target=np.concatenate(targets),
                        transformer=np.concatenate(transformer),
                        cascade=np.concatenate(cascade))
    print("saved predictions to", out)


if __name__ == "__main__":
    main()

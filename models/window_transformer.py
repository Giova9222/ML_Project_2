"""Train and evaluate the WindowTransformer models against CASCADE on one neuron split.
Supports random splits, k-fold CV, and leave-one-dataset-out. Creates
train/val/test symlinks in 'work/', prepares CASCADE-preprocessed windows,
trains (or loads) both the transformer ensemble and a matched CASCADE model, and
saves test predictions to 'results/predictions/'.

Usage:
    python -u models/window_transformer.py --fold 0 --split_seed 0 --max_windows 5000000
    python -u models/window_transformer.py --lodo DS09 --max_windows 5000000
"""
import argparse, glob, json, os, sys
from types import SimpleNamespace
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root, for 'models', 'common' and 'cascade2p'
from models import baseline_model
from cascade2p import utils
from common import EDGE as MIN_EDGE, FS, SMOOTHING, load_trials, neuron_scores, noise_level

# All 25 ground-truth datasets
ALL = ["DS02-OGB1-2-m-V1", "DS03-Cal520-m-S1", "DS04-OGB1-zf-pDp",
       "DS05-Cal520-zf-pDp", "DS06-GCaMP6f-zf-aDp", "DS07-GCaMP6f-zf-dD", "DS08-GCaMP6f-zf-OB",
       "DS09-GCaMP6f-m-V1", "DS10-GCaMP6f-m-V1-neuropil-corrected",
       "DS11-GCaMP6f-m-V1-neuropil-corrected", "DS12-GCaMP6s-m-V1-neuropil-corrected",
       "DS13-GCaMP6s-m-V1-neuropil-corrected", "DS14-GCaMP6s-m-V1", "DS15-GCaMP6s-m-V1",
       "DS16-GCaMP6s-m-V1", "DS17-GCaMP5k-m-V1", "DS18-R-CaMP-m-CA3", "DS19-R-CaMP-m-S1",
       "DS20-jRCaMP1a-m-V1", "DS21-jGECO1a-m-V1",
       "DS28-XCaMPgf-m-V1", "DS29-GCaMP7f-m-V1", "DS30-GCaMP8f-m-V1",
       "DS31-GCaMP8m-m-V1", "DS32-GCaMP8s-m-V1"]

# Held-out neuron fractions per dataset (GCaMP6 V1 + GCaMP8), remaining neurons go to train
TEST_FRAC = {ds: 0.25 for ds in ["DS09", "DS10", "DS11", "DS12", "DS13", "DS14", "DS15", "DS16",
                                  "DS30", "DS31", "DS32"]}     
VAL_FRAC = {"DS11": 0.10, "DS13": 0.10, "DS30": 0.10, "DS31": 0.10}   # GCaMP6f, 6s, 8f, 8m
N_FOLDS = 4
NOISE_LEVELS = range(2, 8)              # CASCADE training noise levels
CASCADE_SAMPLES = 15e6                  # Total samples per noise level, split evenly across datasets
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
    split_name = (f"fold{args.fold}_seed{args.split_seed}" if args.fold is not None else
                  f"lodo_{args.lodo}_seed{args.split_seed}" if args.lodo is not None else
                  f"split_seed{args.split_seed}")
    short = split_name.replace("split_seed", "split")      
    cap = f"_cap{args.max_windows // 1000000}M" if args.max_windows else ""
    tag = f"{short}_bag{args.members}{cap}_w{args.window}_seed{args.seed}_d{args.d}_l{args.layers}"
    return SimpleNamespace(
        split=f"work/{split_name}",
        tag=tag,
        model_path=f"{TRANSFORMER_FOLDER}/{tag}.pt",
        cache=f"work/window_trainset_{short}{cap}_w{args.window}.npz",
        cascade_model=f"cascade_{split_name}")     # CASCADE model trained on the same split


# Split by neuron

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
        files = sorted(os.path.basename(p) for p in glob.glob(f"data/raw/{ds}/*.mat"))
        if not files:
            raise FileNotFoundError(f"no .mat files in data/raw/{ds}")
        files = list(rng.permutation(files))
        if lodo is not None:                                # LODO: hold out the entire target dataset as test
            if ds[:4] == lodo[:4]:
                split["test"][ds] = sorted(files)
                continue
            test_files = []
        elif fold is not None and ds[:4] in TEST_FRAC:      # k-fold: use the requested fold as test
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
                if not os.path.exists(link):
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
    if os.path.exists(saved):
        with open(saved) as f:
            if split != json.load(f):
                raise ValueError(f"fold {fold}: split differs from {saved}; check data/raw/ against the CASCADE commit")


def seed_everything(seed):
    """Seed PyTorch and NumPy and select deterministic cuDNN kernels."""
    torch.manual_seed(seed)
    np.random.seed(seed)                        # used by window subsampling
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")


# Training data (CASCADE's own preprocessing)

def cascade_preprocess(folder, level, per_dataset, win, before_frac=0.5):
    """Extract up to 'per_dataset' training windows for one dataset at one noise level."""
    try:
        X, Y = utils.preprocess_groundtruth_artificial_noise_balanced(
            [folder], before_frac, win, 1 - before_frac, level, FS, SMOOTHING * FS, verbose=0,
            maximum_traces=per_dataset)
        return X.reshape(len(X), -1).astype(np.float32), Y.reshape(-1).astype(np.float32)
    except Exception as e:      # reported here, then caught by the coverage check in cascade_training_set
        print(f"  {os.path.basename(folder)[:4]} noise {level}: no data ({e})", flush=True)
        return np.zeros((0, win), np.float32), np.zeros(0, np.float32)


def cascade_training_set(folders, per_dataset, max_windows, win):
    """Build training windows, targets, noise levels, and dataset indices across all noise levels.
    If 'max_windows' is set, keeps a random subset of that size per noise level.
    """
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
    X, Y, N, D = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ns), np.concatenate(Ds)
    missing = [os.path.basename(folders[d]) for d in range(len(folders)) if not (D == d).any()]
    empty = [level for level, y in zip(NOISE_LEVELS, Ys) if not len(y)]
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


# CASCADE trained on the same neurons 

def train_cascade(names, train_datasets, seed):
    """Train CASCADE on the same training neurons, skipping if already saved."""
    if os.path.exists(os.path.join(CASCADE_FOLDER, names.cascade_model)):
        print("reusing CASCADE model", names.cascade_model, flush=True)
        return
    cfg = dict(baseline_model.OGB_ZF_7P5HZ, model_name=names.cascade_model, training_datasets=train_datasets)
    print("training CASCADE on", f"{names.split}/train", flush=True)
    baseline_model.train(cfg, f"{names.split}/train", model_folder=CASCADE_FOLDER, seed=seed)


# Model 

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
        torch.nn.init.constant_(self.head.bias, 0.1)      # positive init to avoid dead ReLU at start
        self.center = 1 + length // 2      # +1 because the noise token is placed first

    def forward(self, window, noise):
        x = self.embed(window.unsqueeze(1)).transpose(1, 2)
        x = x + self.pos_emb
        noise_token = self.noise_proj(noise.unsqueeze(-1)).unsqueeze(1)
        x = self.encoder(torch.cat([noise_token, x], dim=1))
        out = self.head(x[:, self.center]).squeeze(-1)
        if self.training:                   # keep small gradients for negative outputs during training
            return torch.nn.functional.leaky_relu(out, 0.01)
        return torch.relu(out)              # enforce non-negative rates at inference


def new_model(args):
    return WindowTransformer(args.window, d=args.d, layers=args.layers).to(DEVICE)


def train_member(args, X, Y, noise, steps, val, edge, batch_size=BATCH, patience=1, check_every=900,
                 ema_decay=0.996):
    """Train one bagged model on bootstrap batches with exponential moving average (EMA) weights and early stopping.
    Returns the best EMA model by validation correlation, or None if predictions collapse to a constant.
    """
    model = new_model(args)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05, fused=DEVICE == "cuda")
    # Exponential moving average of weights for validation and inference
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema_decay))
    # Training loop with periodic validation and early stopping
    best_corr, best_state, prev_corr, drops = -1.0, None, -1.0, 0
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for step in range(steps):
            # Sample a bootstrap batch and apply gain, offset, and Gaussian noise augmentation
            idx = torch.randint(0, len(X), (batch_size,), device=DEVICE)            
            gain = torch.empty(len(idx), 1, device=DEVICE).uniform_(0.6, 1.6)    
            offset = torch.empty(len(idx), 1, device=DEVICE).uniform_(-0.1, 0.1)  
            sigma = torch.empty(len(idx), 1, device=DEVICE).uniform_(0, 0.05)     
            x = X[idx] * gain + offset + sigma * torch.randn_like(X[idx])
            n = torch.sqrt((noise[idx] * gain.squeeze(1)) ** 2 + (NOISE_PER_STD * sigma.squeeze(1)) ** 2)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                loss = torch.nn.functional.mse_loss(model(x, n), Y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update_parameters(model)
            losses.append(loss.item())
            # Validate EMA weights and check early stopping
            if (step + 1) % check_every == 0:   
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
    # Restore best EMA weights (or current EMA if no validation check ran)
    if best_state is None:                     
        best_state = ema.module.state_dict()
    model.load_state_dict(best_state)
    print(f"  best val corr {best_corr:.4f}", flush=True)
    return model


def train_members(args, names, X, Y, noise, val, edge):
    """Train and save all bagged models, keeping None for dropped members to preserve indices."""
    Xg, Yg, Ng = (torch.as_tensor(a, dtype=torch.float32, device=DEVICE) for a in (X, Y, noise))
    steps = (len(Xg) + BATCH - 1) // BATCH        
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
    """Load saved bagged models, returning None for any missing file."""
    models = []
    for k in range(args.members):
        path = names.model_path.replace(".pt", f"_m{k}.pt")
        if not os.path.exists(path):
            models.append(None)
            continue
        m = new_model(args)
        m.load_state_dict(torch.load(path, map_location=DEVICE))
        models.append(m)
    return models


# Real recordings for validation and testing 

def load_recordings(folders, edge, win):
    """Load (neuron, dataset, dff, target, counts) trials, with Gaussian-smoothed counts as targets."""
    return [(name, ds, dff, gaussian_filter1d(counts.astype(float), SMOOTHING * FS), counts)
            for folder in folders for name, ds, dff, counts in load_trials(folder, edge, win)]


def windows(trace, size):
    """Extract a zero-padded sliding window of 'size' frames centered on each frame of 'trace'."""
    half = size // 2
    padded = np.pad(trace, (half, size - half - 1))
    return np.lib.stride_tricks.sliding_window_view(padded, size)


def predict_transformer(model, trace):
    X = torch.tensor(np.ascontiguousarray(windows(trace, model.length))).float().to(DEVICE)
    noise = torch.full((len(X),), noise_level(trace)).float().to(DEVICE)
    model.eval()
    with torch.no_grad():
        return model(X, noise).float().cpu().numpy()


def per_neuron_correlation(names, preds, targets):
    """Compute mean per-neuron correlation (equal weight per neuron, skipping spike-free neurons)."""
    neuron = np.concatenate([np.repeat(n, len(p)) for n, p in zip(names, preds)])
    scores = neuron_scores(neuron, np.concatenate(targets), np.concatenate(preds))
    return np.nanmean(list(scores.values()))


def trim(a, edge):
    return a[edge:-edge]


def score(model, recs, edge):
    names, _, dffs, targets, _ = zip(*recs)
    preds = [trim(predict_transformer(model, d), edge) for d in dffs]
    return per_neuron_correlation(names, preds, [trim(t, edge) for t in targets])


def report(label, idx, names, targets, predictions):
    """Print correlation, MSE, and predicted spikes on spike-free trials for each model."""
    sub = lambda a: [a[i] for i in idx]
    gt = np.concatenate(sub(targets))
    print(f"--- {label}: {len(set(sub(names)))} neurons, {len(idx)} trials")
    nospikes = [i for i in idx if targets[i].sum() == 0]
    for name, preds in predictions.items():
        corr = per_neuron_correlation(sub(names), sub(preds), sub(targets))
        mse = np.mean((np.concatenate(sub(preds)) - gt) ** 2)
        fs = np.mean([preds[i].sum() for i in nospikes]) if nospikes else float("nan")
        print(f"  {name:30s} corr {corr:.4f}  MSE {mse:.4f}  spikes on {len(nospikes)} spike-free trials {fs:.2f}")


# Run 

def main():
    
    # Parse arguments and configure deterministic execution
    args = parse_args()
    names = run_names(args)
    win, edge = args.window, max(MIN_EDGE, args.window // 2)      # frames trimmed from each end
    seed_everything(args.seed)
    print(f"run {names.tag} | val {list(VAL_FRAC)} | test {list(TEST_FRAC)}", flush=True)
    
    # Create or load the train/val/test neuron split
    split = make_split(names.split, args.split_seed, args.fold, args.lodo)
    if args.fold is not None:
        check_split(split, args.fold, args.split_seed)
    train_datasets = [ds for ds in ALL if ds in split["train"]]       # all 25, or 24 with --lodo
    for part in ("train", "val", "test"):
        print(part, {ds[:4]: len(f) for ds, f in split[part].items()}, flush=True)
   
    # Train or load the bagged transformer models
    os.makedirs(TRANSFORMER_FOLDER, exist_ok=True)
    val_recs = load_recordings([f"{names.split}/val/{ds}" for ds in split["val"]], edge, win)
    if args.no_train:
        models = load_members(args, names)
    else:
        X, Y, noise, _ = load_training_set(names.cache, [f"{names.split}/train/{ds}" for ds in train_datasets],
                                           int(CASCADE_SAMPLES / len(train_datasets)), args.max_windows, win)
        models = train_members(args, names, X, Y, noise, val_recs, edge)
        del X, Y, noise                         # free RAM before CASCADE trains
        torch.cuda.empty_cache()                # release GPU memory for TensorFlow
    print(f"{sum(m is not None for m in models)}/{len(models)} members alive", flush=True)
    
    # Run transformer predictions on the test set and average across alive members
    test_names, dss, dffs, targets, _ = zip(*load_recordings([f"{names.split}/test/{ds}" for ds in split["test"]],
                                                             edge, win))
    targets = [trim(t, edge) for t in targets]
    member_preds = [[trim(predict_transformer(m, d), edge) for d in dffs] if m is not None else None
                    for m in models]
    transformer = [np.mean([mp[i] for mp in member_preds if mp is not None], axis=0) for i in range(len(dffs))]
    for k, mp in enumerate(member_preds):
        if mp is not None:
            print(f"member {k}: correlation per neuron", per_neuron_correlation(test_names, mp, targets), flush=True)
    
    # Train (or reuse) CASCADE on the same split and predict on the test set
    train_cascade(names, train_datasets, args.seed)
    c_out = baseline_model.predict_many(names.cascade_model, [np.atleast_2d(d) for d in dffs], CASCADE_FOLDER)
    cascade = [trim(np.nan_to_num(np.asarray(o[0], dtype=float)), edge) for o in c_out]
    
    # Report per-dataset and overall test metrics
    print("run", names.tag)
    predictions = {"transformer (average)": transformer, "CASCADE": cascade}
    for ds in sorted(set(dss)):
        report(ds, [i for i, d in enumerate(dss) if d == ds], test_names, targets, predictions)
    report("all test neurons", list(range(len(dss))), test_names, targets, predictions)
    
    # Save frame-level test predictions for downstream analysis (analysis/)
    os.makedirs("results/predictions", exist_ok=True)
    trial = np.concatenate([np.full(len(t), i) for i, t in enumerate(targets)])
    np.savez_compressed(f"results/predictions/{names.tag}.npz",
                        trial=trial,                                                         
                        neuron=np.array(test_names)[trial], dataset=np.array(dss)[trial],
                        noise_level=np.array([noise_level(d) for d in dffs])[trial],
                        dff=np.concatenate([trim(d, edge) for d in dffs]),
                        target=np.concatenate(targets),
                        transformer=np.concatenate(transformer),
                        cascade=np.concatenate(cascade))
    print("saved predictions to", f"results/predictions/{names.tag}.npz")


if __name__ == "__main__":
    main()

import argparse, glob, json, os
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from cascade2p import utils
import baseline_model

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
                    help="training windows kept per noise level after the per-dataset balancing, a random subset, as "
                         "CASCADE's maximum_traces (5000000 = CASCADE's default); 0 = keep all (the reported runs)")
parser.add_argument("--use_members", type=int, default=None, help="with --no_train: average only the first K saved members")
parser.add_argument("--no_train", action="store_true", help="load the saved model instead of training")
args = parser.parse_args()
WIN = args.window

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
if args.lodo is not None and args.fold is not None:
    parser.error("--lodo and --fold are alternatives")
if args.lodo is not None and not any(ds.startswith(args.lodo) for ds in ALL):
    parser.error(f"--lodo {args.lodo}: unknown dataset")
SPLIT_NAME = (f"fold{args.fold}_seed{args.split_seed}" if args.fold is not None else
              f"lodo_{args.lodo}_seed{args.split_seed}" if args.lodo is not None else f"split_seed{args.split_seed}")
SHORT = SPLIT_NAME.replace("split_seed", "split")      # split1 for normal runs, fold0_seed0 for CV
SPLIT = f"work/{SPLIT_NAME}"
CASCADE_MODEL = f"cascade_{SPLIT_NAME}"     # trained on exactly the same neurons as the transformer
MODEL_FOLDER = "results/dataset_run/models"
N_MEMBERS = args.members
CAP = f"_cap{args.max_windows // 1000000}M" if args.max_windows else ""
TAG = f"{SHORT}_bag{N_MEMBERS}{CAP}_w{WIN}_seed{args.seed}_d{args.d}_l{args.layers}"
MODEL_PATH = f"window_models/{TAG}.pt"
PLOTS = f"plots/{TAG}" + (f"_use{args.use_members}" if args.use_members else "")
CACHE = f"work/window_trainset_{SHORT}{CAP}_w{WIN}.npz"
FS = 7.5
EDGE = max(32, WIN // 2)                # frames cut from each end

torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.set_float32_matmul_precision("high")
print(f"run {TAG} | val {list(VAL_FRAC)} | test {list(TEST_FRAC)}", flush=True)


# ---------------- split by neuron ----------------

def make_split(seed):
    """Hold out a seeded random fraction of the neurons (.mat files) of the val / test datasets.
    Writes the lists to SPLIT/split.json and builds SPLIT/{train,val,test}/<dataset>/ with one link per file,
    so CASCADE and the transformer read exactly the same neurons."""
    path = f"{SPLIT}/split.json"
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
        if args.lodo is not None:                           # leave one dataset out: all of it, and only it, is test
            if ds[:4] == args.lodo[:4]:
                split["test"][ds] = sorted(files)
                continue
            test_files = []
        elif args.fold is not None and ds[:4] in TEST_FRAC:    # k-fold: test = k-th quarter of the shuffled neurons
            test_files = list(np.array_split(np.array(files), N_FOLDS)[args.fold])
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
            os.makedirs(f"{SPLIT}/{part}/{ds}", exist_ok=True)
            for name in files:
                link = f"{SPLIT}/{part}/{ds}/{name}"
                if not os.path.exists(link):
                    os.symlink(os.path.abspath(f"data/raw/{ds}/{name}"), link)
    with open(path, "w") as f:
        json.dump(split, f, indent=1)
    return split


SPLIT_LISTS = make_split(args.split_seed)
TRAIN_DATASETS = [ds for ds in ALL if ds in SPLIT_LISTS["train"]]     # all 25, or 24 with --lodo
TRAIN_FOLDERS = [f"{SPLIT}/train/{ds}" for ds in TRAIN_DATASETS]
PER_DATASET = int(15e6 / len(TRAIN_DATASETS))   # CASCADE's balancing: ~15M samples per noise level, shared by datasets
VAL_FOLDERS = [f"{SPLIT}/val/{ds}" for ds in SPLIT_LISTS["val"]]
TEST_FOLDERS = [f"{SPLIT}/test/{ds}" for ds in SPLIT_LISTS["test"]]
for part in ("train", "val", "test"):
    print(part, {ds[:4]: len(f) for ds, f in SPLIT_LISTS[part].items()}, flush=True)


# ---------------- training data (CASCADE's own preprocessing) ----------------

def cascade_preprocess(folder, noise_level, sampling_rate=FS, windowsize=WIN, before_frac=0.5, smoothing=0.2):
    """One dataset at a time, so every window keeps its dataset label. CASCADE permutes and keeps the first
    PER_DATASET samples, which gives the same balancing as one call on all datasets."""
    try:
        X, Y = utils.preprocess_groundtruth_artificial_noise_balanced([folder], before_frac, windowsize, 1 - before_frac,
            noise_level, sampling_rate, smoothing * sampling_rate, verbose=0, maximum_traces=PER_DATASET)
    except Exception as e:                      # e.g. no recording quiet enough for this noise level
        print(f"  {os.path.basename(folder)[:4]} noise {noise_level}: no data ({e})", flush=True)
        return np.zeros((0, windowsize), np.float32), np.zeros(0, np.float32)
    return X.reshape(len(X), -1).astype(np.float32), Y.reshape(-1).astype(np.float32)


def cascade_training_set(folders, noise_levels=range(2, 8)):
    Xs, Ys, Ns, Ds = [], [], [], []
    for level in noise_levels:
        parts = [cascade_preprocess(folder, level) for folder in folders]
        X = np.concatenate([x for x, _ in parts])
        Y = np.concatenate([y for _, y in parts])
        D = np.concatenate([np.full(len(y), d, dtype=np.int16) for d, (_, y) in enumerate(parts)])
        del parts
        if args.max_windows and len(Y) > args.max_windows:     # CASCADE's last step: shuffle, keep maximum_traces
            keep = np.sort(np.random.permutation(len(Y))[:args.max_windows])
            X, Y, D = X[keep], Y[keep], D[keep]
        Xs.append(X)
        Ys.append(Y)
        Ns.append(np.full(len(Y), level, dtype=np.float32))
        Ds.append(D)
        print(f"  noise level {level}: {len(Y)} windows", flush=True)
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ns), np.concatenate(Ds)


# ---------------- CASCADE trained on the same neurons ----------------

def train_cascade():
    """Upstream CASCADE on exactly the transformer's training neurons; skipped if it already exists."""
    if os.path.exists(os.path.join(MODEL_FOLDER, CASCADE_MODEL)):
        print("reusing CASCADE model", CASCADE_MODEL, flush=True)
        return
    cfg = dict(baseline_model.OGB_ZF_7P5HZ, model_name=CASCADE_MODEL, training_datasets=TRAIN_DATASETS)
    print("training CASCADE on", f"{SPLIT}/train", flush=True)
    baseline_model.train(cfg, f"{SPLIT}/train", model_folder=MODEL_FOLDER, overwrite=False)


# ---------------- model ----------------

def sinusoidal(length, d):
    pos = torch.arange(length).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d, 2) * (-np.log(10000.0) / d))
    pe = torch.zeros(length, d)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe.unsqueeze(0)


class WindowTransformer(torch.nn.Module):
    def __init__(self, length=WIN, d=64, heads=8, layers=3):
        super().__init__()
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


def new_model():
    return WindowTransformer(d=args.d, layers=args.layers).cuda()


def train(X, Y, noise, steps, epochs, val, batch_size=1024, patience=1, check_every=900, ema_decay=0.996):
    """One bagging member: batches drawn with replacement from all training windows."""
    model = new_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05, fused=True)
    # running average of the weights: smoother, generalizes better; used for validation and prediction
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema_decay))

    best_corr, best_state, prev_corr, drops, stop = -1.0, None, -1.0, 0, False
    for epoch in range(epochs):
        model.train()
        losses = []
        for step in range(steps):
            idx = torch.randint(0, len(X), (batch_size,), device="cuda")             # with replacement
            gain = torch.empty(len(idx), 1, device="cuda").uniform_(0.6, 1.6)     # random amplitude
            offset = torch.empty(len(idx), 1, device="cuda").uniform_(-0.1, 0.1)  # random baseline
            sigma = torch.empty(len(idx), 1, device="cuda").uniform_(0, 0.05)     # extra noise std
            x = X[idx] * gain + offset + sigma * torch.randn_like(X[idx])
            n = torch.sqrt((noise[idx] * gain.squeeze(1)) ** 2 + (34.8 * sigma.squeeze(1)) ** 2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.mse_loss(model(x, n), Y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update_parameters(model)
            losses.append(loss.item())

            if (step + 1) % check_every == 0:   # validate the averaged model
                corr = score(ema.module, val)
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
                    stop = True
                    break
        if stop:
            break

    if best_state is None:                      # too few steps for any check: use the average as is
        best_state = ema.module.state_dict()
    model.load_state_dict(best_state)
    print(f"  best val corr {best_corr:.4f}", flush=True)
    return model


# ---------------- real recordings for validation and testing ----------------

def load_folder(folder, fs=FS, smoothing=0.2):
    """Returns (neuron, dataset, dff, target) per trial; neuron = 'DSxx/file.mat'."""
    ds = os.path.basename(folder)
    recordings = []
    for path in sorted(glob.glob(os.path.join(folder, "*.mat"))):
        name = f"{ds[:4]}/{os.path.basename(path)}"
        for rec in utils.load_recordings_from_file(path):
            t_new = np.arange(rec["t"][0], rec["t"][-1], 1 / fs)
            dff = np.interp(t_new, rec["t"], rec["dff"])
            dff[0] = dff[1]                                     # first frame is a -1 artifact
            counts, _ = np.histogram(rec["spikes"], bins=np.append(t_new, t_new[-1] + 1 / fs))
            target = gaussian_filter1d(counts.astype(float), smoothing * fs)
            if len(dff) > 2 * EDGE + WIN:                       # skip trials too short to score
                recordings.append((name, ds[:4], dff, target, counts))
    return recordings


def load_folders(folders):
    return [rec for folder in folders for rec in load_folder(folder)]


def calculate_noise_levels(trace, frame_rate):
    return np.nanmedian(np.abs(np.diff(trace))) / np.sqrt(frame_rate) * 100


def windows(trace, size=WIN):
    half = size // 2
    padded = np.pad(trace, (half, size - half - 1))
    return np.lib.stride_tricks.sliding_window_view(padded, size)


def predict_transformer(model, trace):
    X = torch.tensor(np.ascontiguousarray(windows(trace))).float().cuda()
    noise = torch.full((len(X),), calculate_noise_levels(trace, FS)).float().cuda()
    model.eval()
    with torch.no_grad():
        return model(X, noise).float().cpu().numpy()


def per_neuron_correlation(names, preds, targets):
    """Mean over neurons of the correlation. spike-free neurons skipped. Each neuron has equal weight so neurons
    with more trials dont dominate"""
    scores = []
    for name in sorted(set(names)):
        idx = [i for i, n in enumerate(names) if n == name]
        p = np.concatenate([preds[i] for i in idx])
        g = np.concatenate([targets[i] for i in idx])
        if g.std() > 0:
            scores.append(np.corrcoef(p, g)[0, 1])
    return np.nanmean(scores)


def trim(a):
    return a[EDGE:-EDGE]


def score(model, recs):
    names, _, dffs, targets, _ = zip(*recs)
    preds = [trim(predict_transformer(model, d)) for d in dffs]
    return per_neuron_correlation(names, preds, [trim(t) for t in targets])


# ---------------- 1. train or load ----------------

os.makedirs("window_models", exist_ok=True)
val_recs = load_folders(VAL_FOLDERS)

if args.no_train:
    models = []
    for k in range(args.use_members or N_MEMBERS):
        path = MODEL_PATH.replace(".pt", f"_m{k}.pt")
        if not os.path.exists(path):            # dead member that was dropped in training
            models.append(None)
            continue
        m = new_model()
        m.load_state_dict(torch.load(path))
        models.append(m)
else:
    if os.path.exists(CACHE):
        data = np.load(CACHE)
        Xs, Ys, noise, dsi = data["X"], data["Y"], data["noise"], data["ds"]
    else:
        Xs, Ys, noise, dsi = cascade_training_set(TRAIN_FOLDERS)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        try:
            np.savez(CACHE, X=Xs, Y=Ys, noise=noise, ds=dsi)
        except OSError as e:                      # the cache is optional 
            print(f'  cache not saved ({e})', flush=True)
            if os.path.exists(CACHE):
                os.remove(CACHE)
    print(Xs.shape, Ys.shape, noise.shape, flush=True)

    Xg, Yg, Ng = (torch.as_tensor(a, dtype=torch.float32, device="cuda") for a in (Xs, Ys, noise))
    steps = (len(Xg) + 1023) // 1024          # same number of steps for every member
    models = []
    for k in range(N_MEMBERS):
        torch.manual_seed(args.seed * 100 + k)
        print(f"--- member {k}", flush=True)
        m = train(Xg, Yg, Ng, steps, args.epochs, val_recs)
        if m is not None:
            torch.save(m.state_dict(), MODEL_PATH.replace(".pt", f"_m{k}.pt"))
        models.append(m)                       # None keeps the member index = file index
    del Xg, Yg, Ng
    del Xs, Ys, noise, dsi                     # free RAM before CASCADE trains
    torch.cuda.empty_cache()                   # give GPU memory back for TensorFlow

alive = [m for m in models if m is not None]
print(f"{len(alive)}/{len(models)} members alive", flush=True)

# ---------------- 2. test: transformer vs untouched CASCADE ----------------

names, dss, dffs, targets, counts = zip(*load_folders(TEST_FOLDERS))
targets = [trim(t) for t in targets]

member_preds = [[trim(predict_transformer(m, d)) for d in dffs] if m is not None else None for m in models]
outputs = [np.mean([mp[i] for mp in member_preds if mp is not None], axis=0) for i in range(len(dffs))]
for k, mp in enumerate(member_preds):
    if mp is not None:
        print(f"member {k}: correlation per neuron", per_neuron_correlation(names, mp, targets), flush=True)

train_cascade()
c_out = baseline_model.predict_many(CASCADE_MODEL, [np.atleast_2d(d) for d in dffs], MODEL_FOLDER)
cascade_preds = [trim(np.nan_to_num(np.asarray(o[0], dtype=float))) for o in c_out]


def report(label, idx):
    sub = lambda a: [a[i] for i in idx]
    gt = np.concatenate(sub(targets))
    print(f"--- {label}: {len(set(sub(names)))} neurons, {len(idx)} trials")
    rows = [("transformer (average)", outputs), ("CASCADE", cascade_preds)]
    nospikes = [i for i in idx if targets[i].sum() == 0]
    for name, preds in rows:
        corr = per_neuron_correlation(sub(names), sub(preds), sub(targets))
        mse = np.mean((np.concatenate(sub(preds)) - gt) ** 2)
        fs = np.mean([preds[i].sum() for i in nospikes]) if nospikes else float("nan")
        print(f"  {name:30s} corr {corr:.4f}  MSE {mse:.4f}  spikes on {len(nospikes)} spike-free trials {fs:.2f}")


print("run", TAG)
for ds in sorted(set(dss)):
    report(ds, [i for i, d in enumerate(dss) if d == ds])
report("all test neurons", list(range(len(dss))))

# ---------------- 3. save predictions for the analyses ----------------

os.makedirs("results/predictions", exist_ok=True)
trial = np.concatenate([np.full(len(t), i) for i, t in enumerate(targets)])
np.savez(f"results/predictions/{TAG}.npz",
         trial=trial,                                                         # trial index of every frame
         neuron=np.array(names)[trial], dataset=np.array(dss)[trial],
         noise_level=np.array([calculate_noise_levels(d, FS) for d in dffs])[trial],
         dff=np.concatenate([trim(d) for d in dffs]),
         target=np.concatenate(targets),
         transformer=np.concatenate(outputs),
         cascade=np.concatenate(cascade_preds))
print("saved predictions to", f"results/predictions/{TAG}.npz")

# ---------------- 4. a few plots per test dataset ----------------
# dF/F | spike rates of all 3 | spikes of all 3 as points (predicted spikes estimated from the rate)


def rate_to_spikes(rate, t, threshold=0.02):
    """Estimated spike times, same rule for both models: each bump of the rate above `threshold` gets
    round(area of the bump) spikes, placed at the bump's peak."""
    above = np.concatenate([[False], rate > threshold, [False]])
    starts, ends = np.flatnonzero(np.diff(above.astype(int)) == 1), np.flatnonzero(np.diff(above.astype(int)) == -1)
    times = []
    for a, b in zip(starts, ends):
        n = int(round(rate[a:b].sum()))
        times += [t[a + np.argmax(rate[a:b])]] * n
    return np.array(times)


def plot_trial(k):
    name, ds, dff, target, p, cp = names[k], dss[k], dffs[k], targets[k], outputs[k], cascade_preds[k]
    t = (np.arange(len(target)) + EDGE) / FS
    true_spikes = np.repeat(t, trim(counts[k]).astype(int))
    r = np.corrcoef(p, target)[0, 1] if target.std() > 0 else np.nan
    rc = np.corrcoef(cp, target)[0, 1] if target.std() > 0 else np.nan
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(12, 6),
                                        gridspec_kw={"height_ratios": [1, 1.3, 0.8]})
    ax1.plot(t, trim(dff), color="gray", lw=0.8)
    ax1.set_ylabel("dF/F")
    ax1.set_title(f"{name}  trial {k}  transformer r = {r:.2f}  cascade r = {rc:.2f}")
    ax2.plot(t, target, color="black", lw=1, label="ground truth")
    ax2.plot(t, cp, color="tab:blue", lw=1, label="cascade")
    ax2.plot(t, p, color="tab:red", lw=1, label="transformer")
    ax2.set_ylabel("spike rate")
    ax2.legend(loc="upper right", fontsize=8)
    rows = [("transformer", rate_to_spikes(p, t)), ("cascade", rate_to_spikes(cp, t)), ("ground truth", true_spikes)]
    for y, (label, st) in enumerate(rows[::-1]):                  # ground truth at the bottom
        ax3.plot(st, np.full(len(st), y), "o", color="red", ms=3)
    ax3.set_yticks(range(3))
    ax3.set_yticklabels([f"{label} ({len(st)})" for label, st in rows[::-1]])
    ax3.set_ylim(-0.6, 2.6)
    ax3.set_xlabel("time (s)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS}/{ds}_trial_{k:03d}.png", dpi=120)
    plt.close(fig)


os.makedirs(PLOTS, exist_ok=True)
shown = {}
for k, ds in enumerate(dss):
    if shown.get(ds, 0) >= 10:
        continue
    try:                                     # a plotting error must not fail the job (other jobs depend on it)
        plot_trial(k)
        shown[ds] = shown.get(ds, 0) + 1
    except Exception as e:
        print(f"plot {k} failed: {e}", flush=True)

print("saved", sum(shown.values()), "plots to", PLOTS)

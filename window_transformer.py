import argparse, glob, os, time
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from cascade2p import utils
import baseline_model

parser = argparse.ArgumentParser()
parser.add_argument("--test", default="DS04-OGB1-zf-pDp", help="dataset held out for testing")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--d", type=int, default=64, help="token size (d_model)")
parser.add_argument("--layers", type=int, default=3)
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--members", type=int, default=5, help="models in the bagging ensemble")
parser.add_argument("--window", type=int, default=64, help="frames per window")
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


VAL = "DS05-Cal520-zf-pDp"                 # held out from training, used to pick the epoch
DATASET_FOLDERS = [f"data/raw/{ds}" for ds in ALL if ds not in (args.test, VAL)]
VAL_FOLDERS = [f"data/raw/{VAL}"]
TEST_FOLDERS = [f"data/raw/{args.test}"]
CASCADE_MODEL = "cascade_exc24_" + args.test[:4]          # trained on the same datasets as the transformer
MODEL_FOLDER = "results/dataset_run/models"
TAG = f"{args.test[:4]}_bag{args.members}_w{WIN}_seed{args.seed}_d{args.d}_l{args.layers}"
MODEL_PATH = f"window_models/{TAG}.pt"
PLOTS = f"plots/{TAG}"
if args.use_members:
    PLOTS += f"_use{args.use_members}"
CACHE = "work/window_trainset_" + "_".join(ds[:4] for ds in ALL if ds != args.test) + ".npz"
FS = 7.5
EDGE = max(32, WIN // 2)                # frames cut from each end

torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.set_float32_matmul_precision("high")
print(f"run {TAG} | train on {len(DATASET_FOLDERS)} datasets | val {VAL[:4]} | test {args.test[:4]}", flush=True)


# ---------------- training data (CASCADE's own preprocessing) ----------------

def cascade_preprocess(dataset_folders, noise_level, sampling_rate=FS,windowsize=WIN, before_frac=0.5, smoothing=0.2):
    X, Y = utils.preprocess_groundtruth_artificial_noise_balanced(dataset_folders,before_frac,windowsize,1 - before_frac,noise_level,
        sampling_rate,smoothing * sampling_rate,verbose=0,maximum_traces=15000000)
    return np.squeeze(X, -1).astype(np.float32), np.squeeze(Y).astype(np.float32)


def cascade_training_set(dataset_folders, noise_levels=range(2, 8)):
    Xs, Ys, Ns = [], [], []
    for level in noise_levels:
        X, Y = cascade_preprocess(dataset_folders, level)
        Xs.append(X)
        Ys.append(Y)
        Ns.append(np.full(len(Y), level, dtype=np.float32))
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ns)


# ---------------- CASCADE trained on the same datasets ----------------

def train_cascade():
    """Upstream CASCADE on exactly the transformer's training datasets; skipped if it already exists."""
    if os.path.exists(os.path.join(MODEL_FOLDER, CASCADE_MODEL)):
        print("reusing CASCADE model", CASCADE_MODEL, flush=True)
        return
    gt = "work/gt_" + CASCADE_MODEL                     # folder of links to the training datasets
    os.makedirs(gt, exist_ok=True)
    for folder in DATASET_FOLDERS:
        link = os.path.join(gt, os.path.basename(folder))
        if not os.path.exists(link):
            os.symlink(os.path.abspath(folder), link)
    cfg = dict(baseline_model.OGB_ZF_7P5HZ, model_name=CASCADE_MODEL,
               training_datasets=[os.path.basename(f) for f in DATASET_FOLDERS])
    print("training CASCADE on", cfg["training_datasets"], flush=True)
    baseline_model.train(cfg, gt, model_folder=MODEL_FOLDER, overwrite=False)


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
        self.center = 1 + length // 2

    def forward(self, window, noise):
        x = self.embed(window.unsqueeze(1)).transpose(1, 2)
        x = x + self.pos_emb
        n = self.noise_proj(noise.unsqueeze(-1)).unsqueeze(1)
        x = self.encoder(torch.cat([n, x], dim=1))
        out = self.head(x[:, self.center]).squeeze(-1)
        if self.training:                   # leaky in training: negatives keep a small gradient
            return torch.nn.functional.leaky_relu(out, 0.01)
        return torch.relu(out)              # exact zeros at prediction


def train(X, Y, noise, epochs, val, batch_size=1024, patience=1, check_every=900, ema_decay=0.996):
    X = torch.as_tensor(X, dtype=torch.float32, device="cuda")      # no copy if already on the GPU
    Y = torch.as_tensor(Y, dtype=torch.float32, device="cuda")
    noise = torch.as_tensor(noise, dtype=torch.float32, device="cuda")
    val_names, val_dffs, val_targets = val

    model = WindowTransformer(d=args.d, layers=args.layers).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05, fused=True)
    # running average of the weights: smoother, generalizes better; used for validation and prediction
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema_decay))

    steps = (len(X) + batch_size - 1) // batch_size
    best_corr, best_state, prev_corr, drops, stop = -1.0, None, -1.0, 0, False
    for epoch in range(epochs):
        model.train()
        losses = []
        for step in range(steps):
            idx = torch.randint(0, len(X), (batch_size,), device="cuda")   # bootstrap: with replacement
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
                val_preds = [trim(predict_transformer(ema.module, d)) for d in val_dffs]
                corr = per_neuron_correlation(val_names, val_preds, val_targets)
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


# ---------------- real recordings for testing ----------------

def load_folder(folder, fs=FS, smoothing=0.2):
    recordings = []
    for path in sorted(glob.glob(os.path.join(folder, "*.mat"))):
        name = os.path.basename(path)
        for rec in utils.load_recordings_from_file(path):
            t_new = np.arange(rec["t"][0], rec["t"][-1], 1 / fs)
            dff = np.interp(t_new, rec["t"], rec["dff"])
            dff[0] = dff[1]                                     # first frame is a -1 artifact
            counts, _ = np.histogram(rec["spikes"], bins=np.append(t_new, t_new[-1] + 1 / fs))
            target = gaussian_filter1d(counts.astype(float), smoothing * fs)
            recordings.append((name, dff, target))
    return recordings


def load_folders(folders):
    return [rec for folder in folders for rec in load_folder(folder)]


def calculate_noise_levels(trace, frame_rate):
    return np.nanmedian(np.abs(np.diff(trace))) / np.sqrt(frame_rate) * 100


def windows(trace, size=WIN):
    half = size // 2
    padded = np.pad(trace, (half, size - half - 1))
    return np.stack([padded[i:i + size] for i in range(len(trace))])


def predict_transformer(model, trace):
    X = torch.tensor(windows(trace)).float().cuda()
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


# ---------------- 1. train or load ----------------

def trim(a):
    return a[EDGE:-EDGE]


os.makedirs("window_models", exist_ok=True)

if args.no_train:
    models = []
    for k in range(args.use_members or args.members):
        m = WindowTransformer(d=args.d, layers=args.layers).cuda()
        m.load_state_dict(torch.load(MODEL_PATH.replace(".pt", f"_m{k}.pt")))
        models.append(m)
else:
    if os.path.exists(CACHE):
        data = np.load(CACHE)
        Xs, Ys, noise = data["X"], data["Y"], data["noise"]
    else:
        Xs, Ys, noise = cascade_training_set(DATASET_FOLDERS)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    print(Xs.shape, Ys.shape, noise.shape, flush=True)
    val_names, val_dffs, val_targets = zip(*load_folders(VAL_FOLDERS))
    val = (val_names, val_dffs, [trim(t) for t in val_targets])
    Xg, Yg, Ng = (torch.as_tensor(a, dtype=torch.float32, device="cuda") for a in (Xs, Ys, noise))
    models = []
    for k in range(args.members):
        torch.manual_seed(args.seed * 100 + k)
        print(f"--- member {k}", flush=True)
        m = train(Xg, Yg, Ng, args.epochs, val)
        if m is None:
            continue
        torch.save(m.state_dict(), MODEL_PATH.replace(".pt", f"_m{k}.pt"))
        models.append(m)
    del Xg, Yg, Ng
    del Xs, Ys, noise                    # free RAM before CASCADE trains
    torch.cuda.empty_cache()             # give GPU memory back for TensorFlow

# ---------------- 2. test: transformer vs untouched CASCADE ----------------

names, dffs, targets = zip(*load_folders(TEST_FOLDERS))

targets = [trim(t) for t in targets]
gt = np.concatenate(targets)


outputs = [trim(np.mean([predict_transformer(m, d) for m in models], axis=0)) for d in dffs]
for k, m in enumerate(models):
    single = [trim(predict_transformer(m, d)) for d in dffs]
    print(f"member {k}: correlation per neuron", per_neuron_correlation(names, single, targets), flush=True)
pred = np.concatenate(outputs)


train_cascade()
c_out = baseline_model.predict_many(CASCADE_MODEL, [np.atleast_2d(d) for d in dffs], MODEL_FOLDER)
cascade_preds = [trim(np.nan_to_num(np.asarray(o[0], dtype=float))) for o in c_out]
cpred = np.concatenate(cascade_preds)




print("run", TAG)
print("MSE_transf", np.mean((pred - gt) ** 2))
print("MSE_cascade", np.mean((cpred - gt) ** 2))
print("correlation per neuron, transformer", per_neuron_correlation(names, outputs, targets))
print("correlation per neuron, CASCADE", per_neuron_correlation(names, cascade_preds, targets))


nospikes = [i for i, t in enumerate(targets) if t.sum() == 0]     # trials without spikes
if nospikes:
    print(f"spike-free trials ({len(nospikes)}): predicted spikes per trial, "
          f"transformer {np.mean([outputs[i].sum() for i in nospikes])}, "
          f"CASCADE {np.mean([cascade_preds[i].sum() for i in nospikes])}")





















# ---------------- 3. one plot per trial ----------------

os.makedirs(PLOTS, exist_ok=True)
for k, (name, dff, target, p, cp) in enumerate(zip(names, dffs, targets, outputs, cascade_preds)):
    t = (np.arange(len(target)) + EDGE) / FS
    r = np.corrcoef(p, target)[0, 1] if target.std() > 0 else np.nan
    rc = np.corrcoef(cp, target)[0, 1] if target.std() > 0 else np.nan
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 5))
    ax1.plot(t, trim(dff), color="gray", lw=0.8)
    ax1.set_ylabel("dF/F")
    ax1.set_title(f"{name}  trial {k}  transformer r = {r:.2f}  cascade r = {rc:.2f}")
    ax2.plot(t, target, color="black", lw=1, label="ground truth")
    ax2.plot(t, cp, color="tab:blue", lw=1, label="cascade")
    ax2.plot(t, p, color="tab:red", lw=1, label="transformer")
    ax2.set_ylabel("spike rate")
    ax2.set_xlabel("time (s)")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS}/trial_{k:03d}.png", dpi=120)
    plt.close(fig)

print("saved", len(dffs), "plots to", PLOTS)
"""Train the final 5-member WindowTransformer ensemble on all datasets or run spike-rate inference.
Saves and loads the ensemble checkpoint at 'final_model.pt' and outputs smoothed spike rates (spikes/s).
"""
import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root, for 'models' and 'common'
from models import window_transformer as wt
from common import ROOT, FS, WIN, SMOOTHING, noise_level

CHECKPOINT = Path(ROOT) / wt.TRANSFORMER_FOLDER / "final_model.pt"
MEMBERS = 5
STEPS = 6300  # median best validation step across the 20 CV members
MAX_WINDOWS = 5_000_000


def train():
    """Fit five ensemble members on all datasets and save the checkpoint atomically."""
    folders = [Path(ROOT) / "data" / "raw" / ds for ds in wt.ALL]
    missing = [p.name for p in folders if not any(p.glob("*_mini.mat"))]
    if missing:
        raise FileNotFoundError(
            f"Training needs ground truth in data/raw/ ({', '.join(missing)}). "
            f"Download the data or place a trained checkpoint at {CHECKPOINT}.")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU.")

    wt.seed_everything(0)
    per_dataset = int(wt.CASCADE_SAMPLES / len(folders))
    X, Y, noise, ds = wt.cascade_training_set([str(p) for p in folders], per_dataset, MAX_WINDOWS, WIN)
    X_t = torch.as_tensor(X, device="cuda", dtype=torch.float32)
    Y_t = torch.as_tensor(Y, device="cuda", dtype=torch.float32)
    noise_t = torch.as_tensor(noise, device="cuda", dtype=torch.float32)
    del X, Y, noise, ds

    architecture = dict(length=WIN, d=64, layers=3, heads=8)
    args = SimpleNamespace(window=WIN, d=architecture["d"], layers=architecture["layers"], epochs=1)
    states = []
    for seed in range(MEMBERS):
        print(f"Training member {seed + 1}/{MEMBERS} for {STEPS} steps", flush=True)
        torch.manual_seed(seed)
        # No validation pass: train_member returns the last EMA weights
        model = wt.train_member(args, X_t, Y_t, noise_t, steps=STEPS, val=None, edge=0, check_every=STEPS + 1)
        state = model.cpu().state_dict()
        finite = all(torch.isfinite(t).all() for t in state.values())
        if not finite:
            raise RuntimeError(f"Non-finite weights in member {seed}")
        states.append(state)

    checkpoint = dict(architecture=architecture, members=states, fs=FS, smoothing=SMOOTHING,
                      steps=STEPS, max_windows=MAX_WINDOWS, datasets=wt.ALL,
                      batch_size=wt.BATCH, noise_levels=list(wt.NOISE_LEVELS))
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    # write to a temporary file first, so an interrupted save never leaves a broken checkpoint
    with NamedTemporaryFile(dir=CHECKPOINT.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(checkpoint, tmp)
        tmp.replace(CHECKPOINT)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved {CHECKPOINT}")


def load_models(device):
    """Load the saved ensemble checkpoint and return all members in eval mode on 'device'."""
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if checkpoint["fs"] != FS or len(checkpoint["members"]) != MEMBERS:
        raise ValueError("Incompatible sampling rate or incomplete ensemble")
    models = []
    for state in checkpoint["members"]:
        model = wt.WindowTransformer(**checkpoint["architecture"])
        model.load_state_dict(state)
        models.append(model.to(device).eval())
    return models


def predict(dff, frame_rate, *, retrain=False):
    """Predict smoothed spike rates (spikes/s) on the input time grid, training first if needed.
    Resamples each dF/F trace from 'frame_rate' to 'FS' Hz, estimates its noise level, runs
    batched ensemble inference, and interpolates predictions back to the input timestamps.
    """
    dff = np.asarray(dff, dtype=np.float32)
    if dff.ndim not in (1, 2) or not dff.size or not np.isfinite(dff).all():
        raise ValueError("Expected finite dF/F values shaped (frames,) or (neurons, frames)")
    if not np.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError("frame_rate must be positive and finite")
    times = np.arange(dff.shape[-1]) / frame_rate
    grid = np.arange(int(np.floor(times[-1] * FS + 1e-9)) + 1) / FS
    if len(grid) < WIN:
        raise ValueError(f"Need at least {WIN} frames after resampling to {FS} Hz")

    if retrain or not CHECKPOINT.exists():
        train()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_models(device)

    traces = np.atleast_2d(dff)
    result = np.empty_like(traces)
    with torch.inference_mode():
        for row, trace in enumerate(traces):
            x = np.interp(grid, times, trace)
            level = float(noise_level(x))
            X = wt.windows(x, models[0].length)
            rates = np.empty(len(x), dtype=np.float32)
            for start in range(0, len(x), wt.BATCH):
                batch = torch.tensor(X[start:start + wt.BATCH], dtype=torch.float32, device=device)
                noise = torch.full((len(batch),), level, device=device, dtype=torch.float32)
                outs = [model(batch, noise) for model in models]
                counts = torch.stack(outs).mean(0)        # spikes per frame, ensemble mean
                rates[start:start + len(batch)] = counts.cpu().numpy() * FS
            result[row] = np.interp(times, grid, rates)
    return result.reshape(dff.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="NumPy .npy file with dF/F traces")
    parser.add_argument("--frame_rate", type=float, help="input sampling rate in Hz")
    parser.add_argument("--output", type=Path, help="output .npy file (default: spikes.npy)")
    parser.add_argument("--retrain", action="store_true", help="replace the saved ensemble after training")
    args = parser.parse_args()

    if args.input is None:      # no input: only make sure a trained model exists
        if args.frame_rate is not None or args.output is not None:
            parser.error("--frame_rate and --output require --input")
        if args.retrain or not CHECKPOINT.exists():
            train()
        else:
            print(f"Model already available at {CHECKPOINT}")
        return

    if args.frame_rate is None:
        parser.error("--input requires --frame_rate")
    output = args.output
    if output is None:
        output = Path("spikes.npy")
    if output.suffix != ".npy" or output.resolve() == args.input.resolve():
        parser.error("Choose a separate .npy output file")

    dff = np.load(args.input, allow_pickle=False)
    rates = predict(dff, args.frame_rate, retrain=args.retrain)
    np.save(output, rates)
    print(f"Saved spike rates (spikes/s) to {output}")


if __name__ == "__main__":
    main()

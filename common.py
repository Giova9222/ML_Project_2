"""Shared constants and helper functions for training and analysis scripts."""
import glob
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))     # repository root
FS = 7.5             # resampled frame rate in Hz (matches CASCADE 7.5 Hz models)
WIN = 16             # frames per transformer window (2.1 s)
EDGE = 32            # frames trimmed from each end of a trial before scoring
SMOOTHING = 0.2      # Gaussian std (s) used to smooth spike counts into target rates
BROKEN = 50          # noise-level threshold above which recordings are treated as broken

# Calcium indicator for each test dataset
INDICATOR = {"DS09": "GCaMP6f", "DS10": "GCaMP6f", "DS11": "GCaMP6f", "DS12": "GCaMP6s", "DS13": "GCaMP6s",
             "DS14": "GCaMP6s", "DS15": "GCaMP6s", "DS16": "GCaMP6s", "DS30": "GCaMP8f", "DS31": "GCaMP8m",
             "DS32": "GCaMP8s"}


def noise_level(trace, fs=FS):
    """Compute CASCADE's noise level (% * s^1/2) from median frame-to-frame dF/F differences."""
    return np.nanmedian(np.abs(np.diff(trace))) / np.sqrt(fs) * 100


def resample(rec, fs=FS):
    """Resample one ground-truth recording to 'fs' Hz, returning dF/F and per-frame spike counts."""
    t_new = np.arange(rec["t"][0], rec["t"][-1], 1 / fs)
    dff = np.interp(t_new, rec["t"], rec["dff"])
    dff[0] = dff[1]                                     # replace -1 artifact in the first frame
    counts, _ = np.histogram(rec["spikes"], bins=np.append(t_new, t_new[-1] + 1 / fs))
    return dff, counts


def load_trials(folder, edge=EDGE, win=WIN):
    """Load (neuron, dataset, dff, counts) tuples for all valid trials in 'folder'.
    Skips trials too short to score (at most '2 * edge + win' frames).
    """
    from cascade2p import utils
    ds = os.path.basename(folder)[:4]
    trials = []
    for path in sorted(glob.glob(os.path.join(folder, "*.mat"))):
        for rec in utils.load_recordings_from_file(path):
            dff, counts = resample(rec)
            if len(dff) > 2 * edge + win:
                trials.append((f"{ds}/{os.path.basename(path)}", ds, dff, counts))
    return trials


def load_fold_with_spikes(fold, run):
    """Load saved predictions for one fold alongside trimmed ground-truth spike counts per trial."""
    from cascade2p import utils
    pred = np.load(os.path.join(ROOT, "results", "predictions", f"fold{fold}_seed0_{run}.npz"))
    first = np.flatnonzero(np.r_[True, np.diff(pred["trial"]) != 0])     # first frame of each trial
    trial_neuron = list(pred["neuron"][first])                          # 'DSxx/file.mat' of each trial
    # reload the spike counts with the same order and length filter as window_transformer.py
    names, counts = [], []
    for name in dict.fromkeys(trial_neuron):        # unique neurons, in trial order
        ds, file = name.split("/")
        matches = glob.glob(os.path.join(ROOT, "data", "raw", f"{ds}-*", file))
        path, = matches
        for rec in utils.load_recordings_from_file(path):
            dff, trial_counts = resample(rec)
            if len(dff) > 2 * EDGE + WIN:
                names.append(name)
                counts.append(trial_counts[EDGE:-EDGE])
    assert names == trial_neuron, "test trials do not match the predictions"
    for k in range(len(names)):
        n_frames = (pred["trial"] == k).sum()
        assert len(counts[k]) == n_frames, f"trial {k}: length does not match the predictions"
    return pred, names, counts


def neuron_scores(neuron, target, pred, frames=None):
    """Compute per-neuron correlation over all trials (optionally restricted to 'frames').
    Skips spike-free neurons and weights each neuron equally regardless of trial count.
    """
    if frames is None:
        frames = np.ones(len(neuron), bool)
    scores = {}
    for n in np.unique(neuron[frames]):
        m = frames & (neuron == n)
        if target[m].std() > 0:
            if pred[m].std() > 0:
                scores[n] = np.corrcoef(pred[m], target[m])[0, 1]
            else:
                scores[n] = np.nan
    return scores

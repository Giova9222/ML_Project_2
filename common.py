"""Constants and helpers shared by the training script and the analysis scripts."""
import glob, os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))     # the repository
FS = 7.5             # frame rate (Hz) after resampling, as CASCADE's 7.5 Hz models
WIN = 16             # frames per transformer window (2.1 s)
EDGE = 32            # frames cut from each end of a trial before scoring
SMOOTHING = 0.2      # s, std of the Gaussian that turns spike counts into the target rate
BROKEN = 50          # trials with a noise level above this are broken recordings (3 trials: 102, 110, 479)
INDICATOR = {"DS09": "GCaMP6f", "DS10": "GCaMP6f", "DS11": "GCaMP6f", "DS12": "GCaMP6s", "DS13": "GCaMP6s",
             "DS14": "GCaMP6s", "DS15": "GCaMP6s", "DS16": "GCaMP6s", "DS30": "GCaMP8f", "DS31": "GCaMP8m",
             "DS32": "GCaMP8s"}      # the test datasets


def noise_level(trace, fs=FS):
    """CASCADE's noise level of a dF/F trace (% s^1/2): median absolute frame-to-frame change."""
    return np.nanmedian(np.abs(np.diff(trace))) / np.sqrt(fs) * 100


def resample(rec, fs=FS):
    """One recording of a ground-truth .mat file at `fs`: dF/F and the true spike count of every frame."""
    t_new = np.arange(rec["t"][0], rec["t"][-1], 1 / fs)
    dff = np.interp(t_new, rec["t"], rec["dff"])
    dff[0] = dff[1]                                     # first frame is a -1 artifact
    counts, _ = np.histogram(rec["spikes"], bins=np.append(t_new, t_new[-1] + 1 / fs))
    return dff, counts


def load_trials(folder, edge=EDGE, win=WIN):
    """(neuron, dataset, dff, counts) for every trial of the .mat files in `folder`; neuron = 'DSxx/file.mat'.
    Trials too short to score (at most 2 * edge + win frames) are skipped."""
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
    """Saved predictions of one fold (results/predictions/fold<k>_seed0_<run>.npz), plus the true spike counts
    per frame of every test trial, read again from data/raw and trimmed like the predictions."""
    from cascade2p import utils
    pred = np.load(os.path.join(ROOT, "results", "predictions", f"fold{fold}_seed0_{run}.npz"))
    first = np.flatnonzero(np.r_[True, np.diff(pred["trial"]) != 0])     # first frame of every trial
    trial_neuron = list(pred["neuron"][first])                          # 'DS32/<file>.mat' per trial
    names, counts = [], []                         # same order and filter as window_transformer.py
    for name in dict.fromkeys(trial_neuron):
        ds, file = name.split("/")
        path, = glob.glob(os.path.join(ROOT, "data", "raw", f"{ds}-*", file))
        for rec in utils.load_recordings_from_file(path):
            dff, c = resample(rec)
            if len(dff) > 2 * EDGE + WIN:
                names.append(name)
                counts.append(c[EDGE:-EDGE])
    assert names == trial_neuron, "test trials do not match the predictions"
    for k in range(len(names)):
        assert len(counts[k]) == (pred["trial"] == k).sum(), f"trial {k}: length does not match the predictions"
    return pred, names, counts


def neuron_scores(neuron, target, pred, frames=None):
    """{neuron: correlation} for every neuron with at least one spike, on `frames` only if given (bool mask).
    One value per neuron (its trials concatenated), so neurons with more trials do not weigh more."""
    frames = np.ones(len(neuron), bool) if frames is None else frames
    scores = {}
    for n in np.unique(neuron[frames]):
        m = frames & (neuron == n)
        if target[m].std() > 0:
            scores[n] = np.corrcoef(pred[m], target[m])[0, 1] if pred[m].std() > 0 else np.nan
    return scores

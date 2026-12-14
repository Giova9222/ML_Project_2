"""CASCADE baseline: Helmchen lab's code, called as-is (see cascade2p/VENDORED.md).

This module only chooses arguments and folders. Training, ground-truth
calibration and prediction are upstream ``cascade.train_model`` /
``cascade.predict``, unchanged.

They run in a separate Python process (this file executed as a script).
TensorFlow and PyTorch both bundle LLVM and abort with "LLVM ERROR:
inconsistency in registered CommandLine options" when loaded into the same
process. The notebook can therefore use the transformer and the baseline side
by side.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root: cascade2p, also in the CASCADE subprocess

# Upstream pretrained model "OGB_zf_pDp_7.5Hz_smoothing200ms" (its config.yaml).
# Keys not listed take upstream's config_template defaults
# (windowsize 64, before_frac 0.5, filters 31/19/5 x 30/40/50, MSE, Adagrad).
OGB_ZF_7P5HZ = dict(
    sampling_rate=7.5,
    noise_levels=[2, 3, 4, 5, 6, 7],
    smoothing=0.2,
    causal_kernel=0,
    dense_expansion=30,
    nr_of_epochs=10,
    ensemble_size=5,
    batch_size=8192,
)

# Upstream Demo_train.py ("Global_30Hz_25ms").
GLOBAL_30HZ = dict(
    sampling_rate=30,
    noise_levels=list(range(2, 15)),
    smoothing=0.025,
    causal_kernel=0,
)


def train(config, ground_truth_folder, model_folder="models", overwrite=False, seed=0):
    """Upstream ``create_model_folder`` + ``train_model`` (log streamed here).

    ``config`` is an upstream config dict (``model_name``, ``training_datasets``,
    ``sampling_rate``, ``noise_levels``, ...). ``training_datasets`` are folder
    names inside ``ground_truth_folder`` (e.g. a split's train folder). ``seed`` fixes every random number of
    the training (data subsampling, weight initialization, batch order), see ``_seed``.
    """
    for dataset in config["training_datasets"]:
        mats = list((Path(ground_truth_folder) / dataset).glob("*_mini.mat"))
        if not mats or not all(m.exists() for m in mats):  # .exists() follows symlinks
            raise FileNotFoundError(f"No readable *_mini.mat in {Path(ground_truth_folder) / dataset}")

    model_dir = Path(model_folder) / config["model_name"]
    if model_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{model_dir} exists; pass overwrite=True to retrain.")
        shutil.rmtree(model_dir)
    model_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        config_file = Path(tmp) / "config.json"
        config_file.write_text(json.dumps(dict(config)))
        _run_cascade("train", config_file, ground_truth_folder, model_folder, seed)


def predict_many(model_name, matrices, model_folder="models", threshold=0):
    """Upstream ``cascade.predict`` on several (neurons, frames) matrices in one subprocess."""
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(Path(tmp) / "traces.npz", *[np.atleast_2d(m) for m in matrices])
        _run_cascade("predict", model_name, model_folder, threshold, tmp, show_log=False)
        with np.load(Path(tmp) / "predictions.npz") as out:
            return [out[f"arr_{i}"] for i in range(len(matrices))]


def predict(model_name, traces, model_folder="models", threshold=0):
    """Upstream ``cascade.predict``: (neurons, frames) dF/F at the model rate -> spike rates."""
    return predict_many(model_name, [traces], model_folder, threshold)[0]


def _seed(seed):
    """Same training for the same seed: Python, NumPy and TensorFlow random numbers, and deterministic TensorFlow
    kernels (on a GPU some are otherwise nondeterministic)."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def _run_cascade(*args, show_log=True):
    """Run this file as a script in a fresh process and stream its output."""
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([sys.executable, __file__, *map(str, args)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = []
    for line in proc.stdout:
        log.append(line)
        if show_log:
            print(line, end="")
    if proc.wait() != 0:
        raise RuntimeError("CASCADE subprocess failed:\n" + "".join(log[-40:]))


if __name__ == "__main__":  # only reached through _run_cascade
    from cascade2p import cascade

    command, *args = sys.argv[1:]
    if command == "train":
        config_file, ground_truth_folder, model_folder, seed = args
        _seed(int(seed))
        cfg = json.loads(Path(config_file).read_text())
        cascade.create_model_folder(cfg, model_folder=model_folder)
        cascade.train_model(cfg["model_name"], model_folder=model_folder,
                            ground_truth_folder=ground_truth_folder)
    elif command == "predict":
        model_name, model_folder, threshold, tmp = args
        threshold = False if threshold == "False" else int(threshold)
        with np.load(Path(tmp) / "traces.npz") as data:
            matrices = [data[f"arr_{i}"] for i in range(len(data.files))]
        predictions = [cascade.predict(model_name, m, model_folder=model_folder,
                                       threshold=threshold, verbosity=0) for m in matrices]
        np.savez(Path(tmp) / "predictions.npz", *predictions)

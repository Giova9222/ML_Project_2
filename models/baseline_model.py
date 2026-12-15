"""Thin wrapper around the upstream CASCADE baseline (cascade2p).
Delegates training and prediction directly to 'cascade.train_model' and
'cascade.predict'. Runs in a separate subprocess to prevent TensorFlow/PyTorch
LLVM conflicts in the same Python process.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

# Ensure the repo root is on sys.path so cascade2p is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  

# Configuration from upstream model "OGB_zf_pDp_7.5Hz_smoothing200ms" (omitted keys use upstream defaults)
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

def train(config, ground_truth_folder, model_folder="models", overwrite=False, seed=0):
    """Train a CASCADE model in a subprocess (wrapping upstream 'train_model').
    Args:
        config: Upstream config dict (must include 'model_name' and 'training_datasets').
        ground_truth_folder: Directory containing the 'training_datasets' subfolders.
        model_folder: Output directory for the trained model.
        overwrite: If True, replace an existing model with the same name.
        seed: Random seed for deterministic training.
    """
    for dataset in config["training_datasets"]:
        mats = list((Path(ground_truth_folder) / dataset).glob("*_mini.mat"))
        if not mats or not all(m.exists() for m in mats):  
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
    """Upstream 'cascade.predict' on several (neurons, frames) matrices in one subprocess."""
    with tempfile.TemporaryDirectory() as tmp:
        np.savez(Path(tmp) / "traces.npz", *[np.atleast_2d(m) for m in matrices])
        _run_cascade("predict", model_name, model_folder, threshold, tmp, show_log=False)
        with np.load(Path(tmp) / "predictions.npz") as out:
            return [out[f"arr_{i}"] for i in range(len(matrices))]


def predict(model_name, traces, model_folder="models", threshold=0):
    """Predict spike rates from (neurons, frames) dF/F traces at the model's sampling rate."""
    return predict_many(model_name, [traces], model_folder, threshold)[0]


def _seed(seed):
    """Seed Python, NumPy, and TensorFlow, and enable deterministic TF operations."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def _run_cascade(*args, show_log=True):
    """Run this file as a script in a new process and stream its output."""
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


if __name__ == "__main__":  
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

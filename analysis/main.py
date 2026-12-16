"""Rebuild all report tables and figures from saved predictions (CPU only, no retraining).
Inputs:  results/predictions/ (4-fold CV and lodo_*.npz) and data/raw/ (for spike counts).
Outputs: results/summary/ (CSV tables) and report/figures/ (PDF + PNG).
Metric:  mean per-neuron Pearson correlation on edge-trimmed concatenated trials (spike-free skipped).
Each analysis function saves its outputs and returns the figure for reuse in 'results.ipynb'.

Usage:
    python -m analysis.main
"""
import matplotlib
from analysis.cross_validation import cv_tables, fig_results, noise_levels, traces
from analysis.held_out import lodo
from analysis.sanity import sanity_checks
from analysis.spikes import spike_count_calibration, spike_counts
from analysis.utils import FIGURES


def all_results():
    """Generate all report tables and figures in order ('fig_results' reads tables from 'cv_tables')."""
    cv_tables()
    fig_results()
    traces(fold=1, trial=106, out=f"{FIGURES}/example_trace.pdf")
    noise_levels()
    spike_counts()
    spike_count_calibration()
    lodo()
    sanity_checks()


if __name__ == "__main__":
    matplotlib.use("Agg")
    all_results()

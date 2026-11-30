"""Shared joint-tracking metric functions, used by both
compute_tracking_summary.py (the paper's table) and analyze_joint_tracking.py
(the paper's overlay figure) so the two can't drift onto different
definitions of the same numbers.

All three metrics are computed on ONE joint's target/actual arrays within
a chosen window:
  - RMSE (deg): sqrt(mean((actual - target)^2)) in degrees.
  - phase lag (ms): the shift of `actual` relative to `target` that
    maximizes their cross-correlation (mean-removed first).
  - amplitude ratio: std(actual) / std(target) -- 1.0 means actual
    swings with the same amplitude as commanded; < 1 means it's damped.
"""
import csv

import numpy as np

JOINT_PAIRS = {
    "hip_pitch": ("left_hip_pitch", "right_hip_pitch"),
    "knee": ("left_knee", "right_knee"),
    "ankle": ("left_ankle", "right_ankle"),
}


def load_log(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for key in rows[0].keys():
        out[key] = np.array([float(r[key]) if r[key] != "" else np.nan for r in rows])
    # See analyze_joint_tracking.py's original note: real logs' "t" is
    # wall-clock since the process started, sim logs' is sim-time since
    # the viewer started near 0 -- normalize both to start at 0 so a
    # window means "seconds into this log" on either side.
    out["t"] = out["t"] - out["t"][0]
    return out


def window(data, start, length):
    mask = (data["t"] >= start) & (data["t"] <= start + length)
    return {k: v[mask] for k, v in data.items()}


def median_dt(t):
    return float(np.median(np.diff(t)))


def rmse_deg(target, actual):
    return float(np.sqrt(np.mean((np.degrees(actual - target)) ** 2)))


def phase_lag_ms(t, target, actual):
    a = target - np.mean(target)
    b = actual - np.mean(actual)
    corr = np.correlate(b, a, mode="full")
    lag_samples = np.argmax(corr) - (len(a) - 1)
    return lag_samples * median_dt(t) * 1000.0


def amplitude_ratio(target, actual):
    return float(np.std(actual) / np.std(target))


def joint_metrics(data_w, joint_name):
    """data_w: already windowed (see window()). One side, e.g. "left_hip_pitch"."""
    target, actual = data_w[f"{joint_name}_target"], data_w[f"{joint_name}_actual"]
    return {
        "rmse_deg": rmse_deg(target, actual),
        "phase_lag_ms": phase_lag_ms(data_w["t"], target, actual),
        "amp_ratio": amplitude_ratio(target, actual),
    }


def joint_metrics_lr_avg(data_w, pair):
    """Average of the left/right side's metrics for one joint pair (see
    JOINT_PAIRS), e.g. pair=("left_hip_pitch", "right_hip_pitch")."""
    left = joint_metrics(data_w, pair[0])
    right = joint_metrics(data_w, pair[1])
    return {k: (left[k] + right[k]) / 2.0 for k in left}

"""Compares a sim log and a real-hardware log produced by the same --log
flag (playground/dcubot/mujoco_infer.py and hardware/pi/policy_runner.py,
both via hardware/joint_log.py) run with the SAME command, for the
sim2real joint-tracking section of the paper.

Per joint: RMSE(actual, target) in degrees on the real log, and the phase
lag (ms) between them via cross-correlation. Loop-timing stats
(servo_read_ms/infer_ms/write_ms/step_ms: mean/max) come from the real
log only -- the sim log has no meaningful wall-clock latency to report.

Also saves a 3-row overlay figure (one row per joint) of target vs real
actual vs sim actual, over a short window, as both PNG (300dpi) and PDF
(vector) -- see the module-level STYLE comment for the paper's figure
constraints (8pt+ at final size, line style + color for B/W printing).

Usage:
    uv run python scripts/analyze_joint_tracking.py \
        --sim data/paper_logs/sim_vx02.csv --real data/paper_logs/real_vx02.csv \
        --joints left_hip_pitch left_knee left_ankle \
        --window_start 3.0 --window_len 3.0 \
        --out_prefix data/paper_logs/joint_tracking_vx02
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_JOINTS = ["left_hip_pitch", "left_knee", "left_ankle"]
LOOP_FIELDS = ["servo_read_ms", "infer_ms", "write_ms", "step_ms"]

# 2-column paper, ~8cm-wide figure: 8pt+ at final render size, solid vs
# dashed/dotted line styles (not color alone) so B/W printing still
# distinguishes the 3 series.
FIG_WIDTH_IN = 3.2  # ~8cm
FONT_SIZE = 9
DPI = 300
STYLES = {
    "target": dict(linestyle="-", color="black", linewidth=1.1, label="target", zorder=3),
    "real": dict(linestyle="--", color="tab:red", linewidth=1.1, label="real", zorder=2),
    "sim": dict(linestyle=":", color="tab:blue", linewidth=1.3, label="sim", zorder=1),
}


def load_log(path):
    """{"t": array, "<joint>_target": array, ...}, everything as float
    (blank cells -- sim-side timing columns -- become nan)."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    out = {}
    for key in rows[0].keys():
        out[key] = np.array([float(r[key]) if r[key] != "" else np.nan for r in rows])
    return out


def median_dt(t):
    return float(np.median(np.diff(t)))


def phase_lag_ms(t, target, actual):
    """Lag (ms) that best aligns actual to target via cross-correlation of
    the mean-removed signals. Positive = actual lags behind target."""
    a = target - np.mean(target)
    b = actual - np.mean(actual)
    corr = np.correlate(b, a, mode="full")
    lag_samples = np.argmax(corr) - (len(a) - 1)
    return lag_samples * median_dt(t) * 1000.0


def rmse_deg(target, actual):
    return float(np.sqrt(np.mean((np.degrees(actual - target)) ** 2)))


def trim(data, trim_start):
    mask = data["t"] >= trim_start
    return {k: v[mask] for k, v in data.items()}


def summarize(real, joints, trim_start):
    real_t = trim(real, trim_start)
    rows = []
    for name in joints:
        target, actual = real_t[f"{name}_target"], real_t[f"{name}_actual"]
        rows.append({
            "joint": name,
            "rmse_deg": round(rmse_deg(target, actual), 2),
            "phase_lag_ms": round(phase_lag_ms(real_t["t"], target, actual), 1),
        })
    loop = {}
    for field in LOOP_FIELDS:
        if field in real_t and np.any(~np.isnan(real_t[field])):
            vals = real_t[field][~np.isnan(real_t[field])]
            loop[field] = (round(float(np.mean(vals)), 2), round(float(np.max(vals)), 2))
    return rows, loop


def print_and_save_table(rows, loop, out_prefix):
    print("\n| joint | RMSE (deg) | phase lag (ms) |")
    print("|---|---|---|")
    for r in rows:
        print(f"| {r['joint']} | {r['rmse_deg']} | {r['phase_lag_ms']} |")
    print("\n| loop stage | mean (ms) | max (ms) |")
    print("|---|---|---|")
    for field, (mean_v, max_v) in loop.items():
        print(f"| {field} | {mean_v} | {max_v} |")

    path = f"{out_prefix}_summary.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["joint", "rmse_deg", "phase_lag_ms"])
        for r in rows:
            w.writerow([r["joint"], r["rmse_deg"], r["phase_lag_ms"]])
        w.writerow([])
        w.writerow(["loop_stage", "mean_ms", "max_ms"])
        for field, (mean_v, max_v) in loop.items():
            w.writerow([field, mean_v, max_v])
    print(f"\nsaved: {path}")


def plot_overlay(sim, real, joints, window_start, window_len, out_prefix):
    plt.rcParams.update({"font.size": FONT_SIZE})
    fig, axes = plt.subplots(
        len(joints), 1, figsize=(FIG_WIDTH_IN, 1.5 * len(joints)), sharex=True
    )
    axes = np.atleast_1d(axes)

    for ax, name in zip(axes, joints):
        sim_mask = (sim["t"] >= window_start) & (sim["t"] <= window_start + window_len)
        real_mask = (real["t"] >= window_start) & (real["t"] <= window_start + window_len)
        t0 = window_start

        ax.plot(real["t"][real_mask] - t0, np.degrees(real[f"{name}_target"][real_mask]), **STYLES["target"])
        ax.plot(real["t"][real_mask] - t0, np.degrees(real[f"{name}_actual"][real_mask]), **STYLES["real"])
        ax.plot(sim["t"][sim_mask] - t0, np.degrees(sim[f"{name}_actual"][sim_mask]), **STYLES["sim"])
        ax.set_ylabel(f"{name}\n(deg)", fontsize=FONT_SIZE)
        ax.tick_params(labelsize=FONT_SIZE)

    axes[-1].set_xlabel("time (s)", fontsize=FONT_SIZE)
    axes[0].legend(fontsize=FONT_SIZE - 1, loc="upper right", ncol=3, frameon=False)
    fig.tight_layout()

    for ext in ("png", "pdf"):
        path = f"{out_prefix}.{ext}"
        fig.savefig(path, dpi=DPI)
        print(f"saved: {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", required=True, help="sim log CSV (mujoco_infer.py --log)")
    parser.add_argument("--real", required=True, help="real log CSV (policy_runner.py --log)")
    parser.add_argument("--joints", nargs="+", default=DEFAULT_JOINTS)
    parser.add_argument("--trim_start", type=float, default=1.0,
                         help="seconds to drop from the start (torque-on transient) before computing RMSE/phase lag")
    parser.add_argument("--window_start", type=float, default=3.0, help="overlay figure window start, s")
    parser.add_argument("--window_len", type=float, default=3.0, help="overlay figure window length, s")
    parser.add_argument("--out_prefix", required=True)
    args = parser.parse_args()

    sim = load_log(args.sim)
    real = load_log(args.real)

    rows, loop = summarize(real, args.joints, args.trim_start)
    print_and_save_table(rows, loop, args.out_prefix)
    plot_overlay(sim, real, args.joints, args.window_start, args.window_len, args.out_prefix)


if __name__ == "__main__":
    main()

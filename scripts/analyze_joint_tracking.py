"""Paper figure: target vs real-hardware joint tracking, for a short
actively-walking window, one joint per panel (hip_pitch/knee/ankle),
stacked vertically. No sim overlay -- sim and real are separate
episodes/recordings with unrelated gait phase, so a sim line on the same
time axis as a specific real episode doesn't mean anything (see
scripts/compute_tracking_summary.py for the sim-vs-real NUMBERS, which
don't have this problem since each side gets its own window).

Uses scripts/tracking_metrics.py for RMSE/phase-lag so the numbers
annotated on this figure can't drift from the paper's summary table.

Usage:
    uv run python scripts/analyze_joint_tracking.py \
        --real data/paper_logs/real_fwd_1.csv --window_start 25.5 --window_len 2.0 \
        --out_prefix data/paper_logs/joint_tracking_fwd1
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tracking_metrics import load_log, window, joint_metrics

DEFAULT_JOINTS = ["left_hip_pitch", "left_knee", "left_ankle"]

# 2-column paper, ~8cm-wide, <=5cm-tall 3-panel figure.
FIG_WIDTH_IN = 3.15  # 8cm
FIG_HEIGHT_IN = 1.64  # bbox_inches="tight" adds padding (labels/legend); tuned so the saved PNG lands at <=5cm
FONT_SIZE = 8
DPI = 300
STYLES = {
    "target": dict(linestyle="-", color="black", linewidth=1.0, label="target"),
    "real": dict(linestyle="--", color="tab:red", linewidth=1.0, label="real"),
}


def plot_overlay(real, joints, window_start, window_len, out_prefix):
    plt.rcParams.update({"font.size": FONT_SIZE})
    fig, axes = plt.subplots(len(joints), 1, figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), sharex=True)
    axes = np.atleast_1d(axes)
    real_w = window(real, window_start, window_len)
    t = real_w["t"] - window_start

    for ax, name in zip(axes, joints):
        ax.plot(t, np.degrees(real_w[f"{name}_target"]), **STYLES["target"])
        ax.plot(t, np.degrees(real_w[f"{name}_actual"]), **STYLES["real"])
        ax.set_ylabel(name, fontsize=FONT_SIZE)
        ax.tick_params(labelsize=FONT_SIZE, pad=1)

        m = joint_metrics(real_w, name)
        ax.text(
            0.98, 0.92, f"RMSE {m['rmse_deg']:.1f}°, lag {m['phase_lag_ms']:.0f}ms",
            transform=ax.transAxes, fontsize=FONT_SIZE - 2, ha="right", va="top",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.2),
        )

    axes[-1].set_xlabel("time (s)", fontsize=FONT_SIZE)
    # Inside the top panel, not fig.legend() above the figure -- the latter
    # sits outside the nominal figsize, and bbox_inches="tight" then grows
    # the saved canvas to include it, busting the paper's height budget.
    axes[0].legend(fontsize=FONT_SIZE - 2, loc="lower left", ncol=2, frameon=True,
                   framealpha=0.75, edgecolor="none", handlelength=1.2,
                   labelspacing=0.2, borderpad=0.3, columnspacing=0.8)

    for ext in ("png", "pdf"):
        path = f"{out_prefix}.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"saved: {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", required=True)
    parser.add_argument("--joints", nargs="+", default=DEFAULT_JOINTS)
    parser.add_argument("--window_start", type=float, required=True,
                         help="seconds into the real log where it's actively walking")
    parser.add_argument("--window_len", type=float, default=2.0)
    parser.add_argument("--out_prefix", required=True)
    args = parser.parse_args()

    real = load_log(args.real)
    plot_overlay(real, args.joints, args.window_start, args.window_len, args.out_prefix)


if __name__ == "__main__":
    main()

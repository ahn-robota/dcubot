"""Paper figure: target vs real-hardware joint tracking, for a short
actively-walking window, one joint per panel (hip_pitch/knee/ankle),
stacked vertically. No sim overlay -- sim and real are separate
episodes/recordings with unrelated gait phase, so a sim line on the same
time axis as a specific real episode doesn't mean anything (see
scripts/compute_tracking_summary.py for the sim-vs-real NUMBERS, which
live in the paper's table, not on this figure, to avoid two slightly
different-looking RMSE/lag figures for the same thing).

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

from tracking_metrics import load_log, window

DEFAULT_JOINTS = ["left_hip_pitch", "left_knee", "left_ankle"]
SHORT_LABEL = {"hip_pitch": "Hip", "knee": "Knee", "ankle": "Ankle"}

# 2-column paper, 8cm wide x 5cm tall, all 3 panels.
FIG_WIDTH_IN = 3.34  # tuned so bbox_inches="tight" lands the saved PNG at 8cm wide
FIG_HEIGHT_IN = 1.68  # tuned so bbox_inches="tight" lands the saved PNG at 5cm tall
FONT_SIZE = 8
DPI = 300
STYLES = {
    "target": dict(linestyle="-", color="black", linewidth=1.0, label="target"),
    "real": dict(linestyle="--", color="tab:red", linewidth=1.0, label="real"),
}


def short_label(joint_name):
    base = joint_name.replace("left_", "").replace("right_", "")
    return SHORT_LABEL.get(base, base)


def plot_overlay(real, joints, window_start, window_len, out_prefix):
    plt.rcParams.update({"font.size": FONT_SIZE})
    fig, axes = plt.subplots(len(joints), 1, figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), sharex=True)
    axes = np.atleast_1d(axes)
    real_w = window(real, window_start, window_len)
    t = real_w["t"] - window_start

    for ax, name in zip(axes, joints):
        ax.plot(t, np.degrees(real_w[f"{name}_target"]), **STYLES["target"])
        ax.plot(t, np.degrees(real_w[f"{name}_actual"]), **STYLES["real"])
        ax.set_ylabel(short_label(name), fontsize=FONT_SIZE)
        ax.tick_params(labelsize=FONT_SIZE, pad=1)

    axes[-1].set_xlabel("time (s)", fontsize=FONT_SIZE)
    # One shared axis title instead of each panel repeating "left_hip_pitch"
    # etc. in full -- that's what was colliding with the tick labels.
    fig.supylabel("Joint angle (deg)", fontsize=FONT_SIZE)

    # Reserve a top strip via subplots_adjust (not tight_layout, which
    # doesn't know about fig.legend()) so the legend sits INSIDE the
    # nominal figsize instead of above it -- bbox_inches="tight" then has
    # nothing outside the canvas to grow into, keeping the saved size at
    # the paper's 8x5cm budget.
    fig.subplots_adjust(top=0.80, left=0.22, hspace=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=FONT_SIZE, loc="upper center",
               bbox_to_anchor=(0.58, 1.0), ncol=2, frameon=False)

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

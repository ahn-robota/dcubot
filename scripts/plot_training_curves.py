"""Plots a training run's reward/episode-length curves (and, if present,
per-reward-term breakdown) from the CSV scripts/export_training_metrics.py
produces, for the paper's training-curve figure.

Usage:
    uv run python scripts/plot_training_curves.py \
        data/training_logs/long27.csv --out_prefix data/paper_logs/training_long27
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_WIDTH_IN = 3.4  # ~8.5cm, 2-column paper width
FONT_SIZE = 9
DPI = 300
LINESTYLES = ["-", "--", "-.", ":"]
REWARD_TERM_PREFIX = "eval/episode_reward/"
# terms left out of the per-term panel: feet_air_time stays ~0 for the whole run (flat line on the axis)
EXCLUDED_TERMS = {"feet_air_time"}


def load_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["step"]) for r in rows]
    cols = {k: [float(r[k]) if r[k] != "" else float("nan") for r in rows] for k in rows[0].keys() if k != "step"}
    return steps, cols


def plot(steps, cols, out_prefix):
    plt.rcParams.update({"font.size": FONT_SIZE})
    # per-term means only: the exporter also writes a <term>_std column for each term
    term_tags = sorted(k for k in cols if k.startswith(REWARD_TERM_PREFIX) and not k.endswith("_std")
                       and k[len(REWARD_TERM_PREFIX):] not in EXCLUDED_TERMS)
    n_rows = 2 + (1 if term_tags else 0)
    fig, axes = plt.subplots(n_rows, 1, figsize=(FIG_WIDTH_IN, 2.0 * n_rows), sharex=True)

    ax = axes[0]
    ax.plot(steps, cols["eval/episode_reward"], color="black", linewidth=1.2)
    if "eval/episode_reward_std" in cols:
        mean = cols["eval/episode_reward"]
        std = cols["eval/episode_reward_std"]
        lo = [m - s for m, s in zip(mean, std)]
        hi = [m + s for m, s in zip(mean, std)]
        ax.fill_between(steps, lo, hi, color="black", alpha=0.15, linewidth=0)
    ax.set_ylabel("episode reward", fontsize=FONT_SIZE)

    ax = axes[1]
    len_key = "eval/avg_episode_length" if "eval/avg_episode_length" in cols else "eval/episode_length"
    ax.plot(steps, cols[len_key], color="black", linewidth=1.2)
    ax.set_ylabel("episode length", fontsize=FONT_SIZE)

    if term_tags:
        ax = axes[2]
        for i, tag in enumerate(term_tags):
            label = tag[len(REWARD_TERM_PREFIX):]
            ax.plot(steps, cols[tag], label=label, linestyle=LINESTYLES[i % len(LINESTYLES)], linewidth=1.0)
        ax.set_ylabel("reward term", fontsize=FONT_SIZE)
        # below the x axis label, so it never covers the curves
        ax.legend(fontsize=FONT_SIZE - 2, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.38))

    for a in axes:
        a.tick_params(labelsize=FONT_SIZE)
    axes[-1].set_xlabel("training step", fontsize=FONT_SIZE)
    fig.tight_layout()

    for ext in ("png", "pdf"):
        path = f"{out_prefix}.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"saved: {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--out_prefix", required=True)
    args = parser.parse_args()
    steps, cols = load_csv(args.csv_path)
    plot(steps, cols, args.out_prefix)


if __name__ == "__main__":
    main()

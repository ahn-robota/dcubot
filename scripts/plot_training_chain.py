"""Plots a chain of training runs, each restored from a checkpoint of the
previous one, as one figure on a cumulative step axis -- for the paper's
"training history of the deployed policy" figure. Reads the per-run CSVs
scripts/export_training_metrics.py writes.

Each segment is given as <csv>:<last_step>:<label>. <last_step> is the step
of the checkpoint the NEXT run was restored from (the part of the run that
leads to the deployed policy); rows after it are dropped. The next run's
step-0 eval re-scores that same checkpoint under the next run's settings,
so the jump at a boundary is the change in reward/environment, not
learning. Segments are drawn as separate lines with a dashed line at each
boundary.

Usage (the long27 chain, deployed as hardware/policies/current.onnx):
    uv run python scripts/plot_training_chain.py \
        data/training_logs/long18.csv:12779520:long18 \
        data/training_logs/long23.csv:17039360:long23 \
        data/training_logs/long24.csv:25559040:long24 \
        data/training_logs/long25.csv:8519680:long25 \
        data/training_logs/long26.csv:25559040:long26 \
        data/training_logs/long27.csv:23429120:long27 \
        --out_prefix data/paper_logs/training_chain_long18_long27
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_WIDTH_IN = 7.0  # full text width (figure* in a 2-column paper)
FONT_SIZE = 9
DPI = 300
# reward terms present in every run of the chain (later runs add more terms,
# which would start mid-figure); same definitions throughout
TERMS = [
    ("eval/episode_reward/tracking_lin_vel", "tracking_lin_vel", "-"),
    ("eval/episode_reward/tracking_ang_vel", "tracking_ang_vel", "--"),
    ("eval/episode_reward/imitation", "imitation", ":"),
]


def load_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k: (float(v) if v != "" else float("nan")) for k, v in r.items()} for r in rows]


def parse_segment(spec):
    path, last_step, label = spec.rsplit(":", 2)
    return path, int(last_step), label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("segments", nargs="+", help="<csv>:<last_step>:<label>, in training order")
    parser.add_argument("--out_prefix", required=True)
    args = parser.parse_args()

    segments = []
    offset = 0
    for spec in args.segments:
        path, last_step, label = parse_segment(spec)
        rows = [r for r in load_csv(path) if r["step"] <= last_step]
        segments.append((label, offset, last_step, rows))
        offset += last_step

    plt.rcParams.update({"font.size": FONT_SIZE})
    fig, axes = plt.subplots(3, 1, figsize=(FIG_WIDTH_IN, 6.0), sharex=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for label, off, last_step, rows in segments:
        x = [(off + r["step"]) / 1e6 for r in rows]

        mean = [r["eval/episode_reward"] for r in rows]
        std = [r["eval/episode_reward_std"] for r in rows]
        axes[0].plot(x, mean, color="black", linewidth=1.2, marker="o", markersize=2)
        axes[0].fill_between(x, [m - s for m, s in zip(mean, std)], [m + s for m, s in zip(mean, std)],
                             color="black", alpha=0.12, linewidth=0)

        axes[1].plot(x, [r["eval/avg_episode_length"] for r in rows], color="black", linewidth=1.2,
                     marker="o", markersize=2)

        for i, (tag, name, ls) in enumerate(TERMS):
            axes[2].plot(x, [r[tag] for r in rows], color=colors[i], linestyle=ls, linewidth=1.0,
                         label=name if off == 0 else None)

        for ax in axes:
            if off > 0:
                ax.axvline(off / 1e6, color="gray", linestyle="--", linewidth=0.7)
        axes[0].text((off + last_step / 2) / 1e6, 1.02, label, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", fontsize=FONT_SIZE - 1)

    axes[0].set_ylabel("episode reward")
    axes[1].set_ylabel("episode length")
    axes[2].set_ylabel("reward term")
    axes[2].set_xlabel("cumulative training steps (M)")
    axes[2].legend(fontsize=FONT_SIZE - 1, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    axes[2].set_xlim(0, offset / 1e6)
    for a in axes:
        a.tick_params(labelsize=FONT_SIZE)
    fig.tight_layout()

    for ext in ("png", "pdf"):
        path = f"{args.out_prefix}.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"saved: {path}")
    plt.close(fig)
    print("segments:", ", ".join(f"{l} {o / 1e6:.1f}-{(o + s) / 1e6:.1f}M" for l, o, s, _ in segments))


if __name__ == "__main__":
    main()

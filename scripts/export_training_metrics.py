"""Exports a training run's tensorboardX scalars (written by
playground/common/runner.py's progress_callback, one add_scalar() call per
metric per eval) to a flat CSV -- one row per eval step, one column per
metric (reward, episode length, per-reward-term curves, sps, walltime,
...). Meant to run where the checkpoint actually lives (the lab PC);
see docs/TRAINING_RECIPE.md for where training writes checkpoints/<run>/.

Usage:
    uv run python scripts/export_training_metrics.py \
        checkpoints/long27 data/training_logs/long27.csv
"""
import argparse
import csv

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def export(checkpoint_dir, out_csv):
    ea = EventAccumulator(str(checkpoint_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = sorted(ea.Tags()["scalars"])
    if not tags:
        raise SystemExit(f"no scalar tags found in {checkpoint_dir} -- wrong dir, or no events.out.tfevents.* there?")

    by_step = {}
    for tag in tags:
        for event in ea.Scalars(tag):
            by_step.setdefault(event.step, {})[tag] = event.value

    steps = sorted(by_step)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step"] + tags)
        writer.writeheader()
        for step in steps:
            row = {"step": step}
            row.update(by_step[step])
            writer.writerow(row)

    print(f"{len(steps)} eval rows, {len(tags)} metrics -> {out_csv}")
    print("tags:", tags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir", help="e.g. checkpoints/long27 (has events.out.tfevents.* directly in it)")
    parser.add_argument("out_csv", help="e.g. data/training_logs/long27.csv")
    args = parser.parse_args()
    export(args.checkpoint_dir, args.out_csv)

"""Paper table: per-joint (hip_pitch/knee/ankle, left+right averaged)
RMSE/phase-lag/amplitude-ratio, sim (1 run) vs real (mean +- std over 3
repeats) -- same metric definitions and same kind of window (a short,
actively-walking span, not a time-aligned one: sim and real are separate
episodes/recordings, so they're each windowed independently) on both
sides, per scripts/tracking_metrics.py.

Usage:
    uv run python scripts/compute_tracking_summary.py \
        --sim data/paper_logs/sim_fwd.csv --sim_window_start 0.25 \
        --real data/paper_logs/real_fwd_1.csv data/paper_logs/real_fwd_2.csv data/paper_logs/real_fwd_3.csv \
        --real_window_starts 25.5 9.75 19.0 \
        --window_len 2.0 --out data/paper_logs/tracking_summary.csv
"""
import argparse
import csv

import numpy as np

from tracking_metrics import JOINT_PAIRS, load_log, window, joint_metrics_lr_avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", required=True)
    parser.add_argument("--sim_window_start", type=float, required=True)
    parser.add_argument("--real", nargs="+", required=True)
    parser.add_argument("--real_window_starts", type=float, nargs="+", required=True)
    parser.add_argument("--window_len", type=float, default=2.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    assert len(args.real) == len(args.real_window_starts), "--real and --real_window_starts must pair up 1:1"

    sim_data = window(load_log(args.sim), args.sim_window_start, args.window_len)
    real_runs = [
        window(load_log(path), start, args.window_len)
        for path, start in zip(args.real, args.real_window_starts)
    ]

    rows = []
    for joint, pair in JOINT_PAIRS.items():
        sim_m = joint_metrics_lr_avg(sim_data, pair)
        real_m = [joint_metrics_lr_avg(d, pair) for d in real_runs]
        row = {"joint": joint, "sim_rmse_deg": round(sim_m["rmse_deg"], 2),
               "sim_phase_lag_ms": round(sim_m["phase_lag_ms"], 1),
               "sim_amp_ratio": round(sim_m["amp_ratio"], 2)}
        for key, out_key in (("rmse_deg", "rmse_deg"), ("phase_lag_ms", "phase_lag_ms"), ("amp_ratio", "amp_ratio")):
            vals = np.array([m[key] for m in real_m])
            row[f"real_{out_key}_mean"] = round(float(vals.mean()), 2)
            row[f"real_{out_key}_std"] = round(float(vals.std()), 2)
        rows.append(row)

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved: {args.out}")

    print("\n| joint | sim RMSE (deg) | real RMSE (deg) | sim lag (ms) | real lag (ms) | sim amp ratio | real amp ratio |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['joint']} | {r['sim_rmse_deg']} | {r['real_rmse_deg_mean']} ± {r['real_rmse_deg_std']} "
            f"| {r['sim_phase_lag_ms']} | {r['real_phase_lag_ms_mean']} ± {r['real_phase_lag_ms_std']} "
            f"| {r['sim_amp_ratio']} | {r['real_amp_ratio_mean']} ± {r['real_amp_ratio_std']} |"
        )


if __name__ == "__main__":
    main()

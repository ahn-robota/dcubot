"""Exports the 13 joints' MJCF hinge axis + range, alongside their real
servo id/invert flag, to one CSV -- reference data for the paper's CAD
translucent-joint-configuration figure (axis arrows/labels drawn over the
CAD render). Pulled straight from the MJCF and hardware/dcubot_hw_config.json
rather than retyped by hand, so it can't drift out of sync with either.

Usage:
    uv run python scripts/export_joint_axes.py --out data/paper_logs/joint_axes.csv
"""
import argparse
import csv
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hardware.hw_config import inverted_joints, load, servo_ids

MJCF_PATH = "playground/dcubot/xmls/dcubot_train.xml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mjcf", default=MJCF_PATH)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config = load()
    ids = servo_ids(config)
    inverted = inverted_joints(config)

    root = ET.parse(args.mjcf).getroot()
    rows = []
    for joint in root.iter("joint"):
        name = joint.get("name")
        if name not in ids:  # skips the freejoint and any backlash joints
            continue
        ax, ay, az = (float(v) for v in joint.get("axis").split())
        lo, hi = (float(v) for v in joint.get("range").split())
        rows.append({
            "joint": name,
            "axis_x": ax, "axis_y": ay, "axis_z": az,
            "range_deg_lo": round(math.degrees(lo), 1),
            "range_deg_hi": round(math.degrees(hi), 1),
            "servo_id": ids[name],
            "hw_invert": name in inverted,
        })
    # MJCF declaration order already matches the actuator/obs order
    # (policy_constants.ACTUATOR_ORDER) -- keep it instead of sorting.

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} joints -> {args.out}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()

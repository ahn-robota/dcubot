"""Shared CSV joint-tracking logger for sim (playground/dcubot/mujoco_infer.py)
and real (hardware/pi/policy_runner.py) runs -- same column schema from both
sides, so a sim log and a real log of the same command can be loaded and
compared directly (see scripts/analyze_joint_tracking.py).

Pure stdlib only (csv/time) -- must import on the Pi, which has neither
jax nor mujoco, same constraint as playground/dcubot/policy_constants.py.
"""
import csv
import time


class JointLogWriter:
    """One row per control tick: t, then <joint>_target/<joint>_actual
    (radians) for every name in joint_names, then whatever extra_fields
    the caller declared up front (e.g. timing columns -- real-only, left
    blank from the sim side)."""

    def __init__(self, path, joint_names, extra_fields=()):
        self.joint_names = list(joint_names)
        self._file = open(path, "w", newline="")
        fieldnames = ["t"]
        for name in self.joint_names:
            fieldnames += [f"{name}_target", f"{name}_actual"]
        fieldnames += list(extra_fields)
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        self._writer.writeheader()
        self._t0 = time.time()

    def log(self, target, actual, t=None, **extra):
        """target/actual: {joint_name: radians}. t: override the
        wall-clock timestamp (e.g. sim time counter*dt) -- omit to use
        time.time() - the writer's own start time."""
        row = {"t": round(t if t is not None else time.time() - self._t0, 4)}
        for name in self.joint_names:
            row[f"{name}_target"] = target[name]
            row[f"{name}_actual"] = actual[name]
        row.update(extra)
        self._writer.writerow(row)

    def close(self):
        self._file.close()

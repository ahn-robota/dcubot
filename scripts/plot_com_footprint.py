"""CoM + footprint plot for the paper, SIMULATION ONLY (real-robot
kinematic odometry was ruled out for this paper -- no foot slip/yaw
correction, drift too large to trust; see the session's feasibility
review). The figure says "Simulation" directly on it so it can't be
mistaken for a hardware measurement.

Runs a policy rollout headless (no viewer -- same per-tick math as
playground/dcubot/mujoco_infer.py's run(), just without mujoco.viewer so
this can run on a machine with no display) at a fixed command, and logs,
every control tick:
  - the whole-body CoM: data.subtree_com[0] (body 0 is the kinematic
    tree's root, so its subtree is literally the entire robot -- NOT
    data.qpos[0:3], which is only the floating-base frame's own origin).
  - each foot's touchdown: the control tick get_feet_contacts() flips
    False->True for that foot, at the foot site's (x, y, yaw).

Draws a top-view (main) plot: CoM trajectory as a line, each touchdown as
a small rectangle (sized from the foot collision geom's own AABB,
oriented by the foot's yaw at that instant) -- plus an optional 3D plot.

Usage:
    uv run python scripts/plot_com_footprint.py hardware/policies/current.onnx \
        --symmetric_trained --fix_neck --vx 0.26 --duration 8 \
        --out_prefix data/paper_logs/com_footprint_fwd
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers the '3d' projection)
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from playground.dcubot import mujoco_infer
from playground.dcubot.mujoco_infer import MjInfer
from playground.dcubot.symmetry import SymmetricPolicy

FIG_WIDTH_IN = 3.4
FONT_SIZE = 9
DPI = 300
FOOT_STYLE = {
    "left": dict(edgecolor="tab:red", facecolor="none", linewidth=1.0),
    "right": dict(edgecolor="tab:blue", facecolor="none", linewidth=1.0),
}


def foot_rect_size(model, geom_name):
    """(length, width) in meters from the collision geom's own local AABB
    half-extents -- not hardcoded, so it tracks the actual foot mesh."""
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    half = model.geom_aabb[gid][3:6]
    return 2 * float(half[0]), 2 * float(half[1])


def run_rollout(onnx_path, model_path, symmetric_trained, fix_neck, vx, duration):
    infer = MjInfer(model_path, onnx_path, standing=False)
    if symmetric_trained:
        infer.policy = SymmetricPolicy(infer.policy, pre_tanh=True)
    infer.fix_neck = fix_neck
    infer.commands[0] = vx

    sites = {"left": infer.model.site("left_foot").id, "right": infer.model.site("right_foot").id}
    com_xyz = []
    footsteps = []  # (foot, x, y, yaw)
    prev_contact = {"left": False, "right": False}

    n_ticks = int(duration / (infer.sim_dt * infer.decimation))
    counter = 0
    for _ in range(n_ticks * infer.decimation):
        mujoco.mj_step(infer.model, infer.data)
        counter += 1
        if counter % infer.decimation != 0:
            continue

        obs = infer.get_obs(infer.data, infer.policy_command(infer.data))
        action = infer.policy.infer(obs)
        infer.last_last_last_action = infer.last_last_action.copy()
        infer.last_last_action = infer.last_action.copy()
        infer.last_action = action.copy()

        infer.motor_targets = infer.default_actuator + action * infer.action_scale
        if infer.fix_neck:
            infer.motor_targets[infer.neck_index] = infer.default_actuator[infer.neck_index]
        if mujoco_infer.USE_MOTOR_SPEED_LIMITS:
            step = infer.max_motor_velocity * (infer.sim_dt * infer.decimation)
            infer.motor_targets = np.clip(
                infer.motor_targets, infer.prev_motor_targets - step, infer.prev_motor_targets + step
            )
            infer.prev_motor_targets = infer.motor_targets.copy()
        infer.data.ctrl = infer.motor_targets.copy()

        com_xyz.append(infer.data.subtree_com[0].copy())
        left, right = infer.get_feet_contacts(infer.data)
        contact = {"left": left, "right": right}
        for foot in ("left", "right"):
            if contact[foot] and not prev_contact[foot]:
                pos = infer.data.site_xpos[sites[foot]].copy()
                rot = infer.data.site_xmat[sites[foot]].reshape(3, 3)
                yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
                footsteps.append((foot, float(pos[0]), float(pos[1]), yaw))
            prev_contact[foot] = contact[foot]

    return np.array(com_xyz), footsteps, infer.model


def plot_topview(ax, com_xyz, footsteps, model):
    ax.plot(com_xyz[:, 0], com_xyz[:, 1], color="black", linewidth=1.0, label="CoM", zorder=2)
    sizes = {
        "left": foot_rect_size(model, "left_foot_collision"),
        "right": foot_rect_size(model, "right_foot_collision"),
    }
    seen = set()
    for foot, x, y, yaw in footsteps:
        length, width = sizes[foot]
        label = foot if foot not in seen else None
        seen.add(foot)
        rect = Rectangle((-length / 2, -width / 2), length, width, **FOOT_STYLE[foot], label=label, zorder=1)
        t = Affine2D().rotate(yaw).translate(x, y) + ax.transData
        rect.set_transform(t)
        ax.add_patch(rect)
    ax.set_xlabel("x (m)", fontsize=FONT_SIZE)
    ax.set_ylabel("y (m)", fontsize=FONT_SIZE)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=FONT_SIZE)
    ax.set_title("Simulation", fontsize=FONT_SIZE)
    # Legend is added in main() via fig.legend(), in figure (not axes)
    # fraction -- set_aspect("equal") on this long/narrow data shrinks the
    # Axes' own box height a lot, so an axes-fraction bbox_to_anchor here
    # ends up only a few points below the box: about the same absolute
    # distance as the xlabel's own fixed offset, so they'd overlap.


def plot_3d(ax, com_xyz, footsteps):
    ax.plot(com_xyz[:, 0], com_xyz[:, 1], com_xyz[:, 2], color="black", linewidth=1.0)
    for foot, x, y, _ in footsteps:
        ax.scatter([x], [y], [0], color=FOOT_STYLE[foot]["edgecolor"], s=8)
    ax.set_xlabel("x (m)", fontsize=FONT_SIZE)
    ax.set_ylabel("y (m)", fontsize=FONT_SIZE)
    ax.set_zlabel("z (m)", fontsize=FONT_SIZE)
    ax.tick_params(labelsize=FONT_SIZE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx_model_path")
    parser.add_argument("--model_path", default="playground/dcubot/xmls/scene_flat_terrain.xml")
    parser.add_argument("--symmetric_trained", action="store_true")
    parser.add_argument("--fix_neck", action="store_true", default=True)
    parser.add_argument("--vx", type=float, default=0.26)
    parser.add_argument("--duration", type=float, default=8.0, help="seconds of sim time to roll out")
    parser.add_argument("--with_3d", action="store_true", help="also save a 3D version")
    parser.add_argument("--out_prefix", required=True)
    args = parser.parse_args()

    com_xyz, footsteps, model = run_rollout(
        args.onnx_model_path, args.model_path, args.symmetric_trained, args.fix_neck, args.vx, args.duration
    )
    print(f"{len(com_xyz)} CoM samples, {len(footsteps)} footsteps "
          f"({sum(1 for f in footsteps if f[0] == 'left')} left / {sum(1 for f in footsteps if f[0] == 'right')} right)")

    plt.rcParams.update({"font.size": FONT_SIZE})
    # Top-view is an x/y-equal-aspect plot of a long, narrow strip (walking
    # forward covers meters in x, centimeters in y) -- size the figure to
    # that real aspect ratio instead of a fixed square, or set_aspect("equal")
    # just shrinks the plotted box and leaves most of a square figure blank.
    xs = com_xyz[:, 0]
    ys = np.concatenate([com_xyz[:, 1]] + [[f[2]] for f in footsteps]) if footsteps else com_xyz[:, 1]
    x_span = max(float(xs.max() - xs.min()), 0.2)
    y_span = max(float(ys.max() - ys.min()), 0.2)
    topview_height = FIG_WIDTH_IN * (y_span / x_span) + 0.8  # + title/legend margin

    if args.with_3d:
        fig = plt.figure(figsize=(FIG_WIDTH_IN * 2, max(topview_height, FIG_WIDTH_IN)))
        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        plot_topview(ax1, com_xyz, footsteps, model)
        plot_3d(ax2, com_xyz, footsteps)
    else:
        fig, ax1 = plt.subplots(figsize=(FIG_WIDTH_IN, topview_height + 0.5))
        plot_topview(ax1, com_xyz, footsteps, model)
    # Figure-fraction (not axes-fraction) placement -- see plot_topview's
    # comment on why axes-fraction broke down for this particular plot.
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=FONT_SIZE - 1, frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3)
    # No tight_layout(): it doesn't know about the legend placed outside the
    # axes and ends up shrinking the axes box into it. bbox_inches="tight"
    # on save crops to the true rendered extent instead.

    for ext in ("png", "pdf"):
        path = f"{args.out_prefix}.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        print(f"saved: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()

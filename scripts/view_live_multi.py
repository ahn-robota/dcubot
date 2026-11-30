"""Live, interactive MuJoCo viewer of N parallel policy rollouts in one window.

Companion to render_checkpoints.py (which renders an offline video) -- this
opens an actual mujoco.viewer window you can orbit/zoom with the mouse while
it keeps stepping, instead of writing a video file. mujoco.viewer only takes
one mjModel/mjData pair, so env 0 drives the viewer's main scene and envs
1..N-1 are injected every frame as extra geoms into the viewer's user_scn
(the standard trick for showing more than one model/data pair in a single
viewer window). Reuses render_checkpoints.py's env setup/stepping so the two
scripts can't drift apart on how envs/commands are built.

Usage:
    uv run python scripts/view_live_multi.py hardware/policies/current.onnx \
        --num_envs 64 --symmetric_trained
    (add --lin_vel_x/--lin_vel_y/--ang_vel_yaw MIN MAX to sample commands from
    the range the policy was trained on, same flags as render_checkpoints.py)

    uv run python scripts/view_live_multi.py hardware/policies/current.onnx \
        --num_envs 1 --symmetric_trained --interactive
    (drive env 0's command by hand instead of a random one -- W/S for
    lin_vel_x, A/D for lin_vel_y, Q/E for ang_vel_yaw, R to zero it; only
    env 0 is ever keyboard-driven, so --interactive with num_envs>1 leaves
    the rest on random commands. Deliberately NOT arrow keys/space: mujoco's
    own viewer already binds Left/Right arrow to its history step
    back/forward and Space to pause, so a key_callback on those either does
    nothing visible or fights the built-in action -- confirmed 2026-11-18 by
    dumping _simulate's compiled-in help-overlay strings, which pair "Left /
    Right arrow" with "Step Back / Forward" and "Space" with "Play / Pause".)
"""

import argparse
import pathlib
import sys

import glfw
import mujoco
import mujoco.viewer
import numpy as np

# running this file directly (not via `-m`) puts scripts/ itself on sys.path,
# shadowing the repo root -- add the root so `scripts.render_checkpoints`
# below resolves the same way it does for `-m scripts.view_live_multi`.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from playground.dcubot.joystick import default_config
from scripts.render_checkpoints import make_envs, maybe_act, step_envs

ARROW_HEIGHT = 0.45  # m, above the robot's base -- clears the head
ARROW_MIN_LEN = 0.08
ARROW_MAX_LEN = 0.25
ARROW_RADIUS = 0.01
ARROW_RGBA = np.array([1.0, 0.8, 0.0, 1.0], dtype=np.float32)
ARROW_DEADZONE = 1e-3  # m/s; skip drawing for ~zero planar commands


def _add_command_arrows(envs, max_planar_speed, scn):
    """Append one arrow geom per env into scn, pointing (in world frame) the
    way each env's planar lin_vel command asks it to go -- commands are in
    the robot's own body frame, so this rotates by the env's current base
    orientation every frame (not just its initial one)."""
    for infer in envs:
        vx, vy = infer.commands[0], infer.commands[1]
        speed = float(np.hypot(vx, vy))
        if speed < ARROW_DEADZONE:
            continue
        local_dir = np.array([vx / speed, vy / speed, 0.0])
        world_dir = np.zeros(3)
        mujoco.mju_rotVecQuat(world_dir, local_dir, infer.data.qpos[3:7])

        start = infer.data.qpos[0:3].copy()
        start[2] = ARROW_HEIGHT
        length = ARROW_MIN_LEN + (ARROW_MAX_LEN - ARROW_MIN_LEN) * min(speed / max_planar_speed, 1.0)
        end = start + world_dir * length

        if scn.ngeom >= scn.maxgeom:
            return
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), ARROW_RGBA,
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, ARROW_RADIUS, start, end)
        scn.ngeom += 1


CMD_STEP_LIN = 0.05  # m/s per arrow-key press
CMD_STEP_ANG = 0.1  # rad/s per A/D press


def _make_key_callback(env, ranges):
    """W/S nudge env's lin_vel_x, A/D nudge lin_vel_y, Q/E nudge ang_vel_yaw,
    R zeros all three. Using letters (not arrow keys/space) on purpose --
    see the module docstring for why those collide with mujoco's own
    built-in viewer shortcuts."""

    def on_key(keycode):
        vx, vy, vyaw = env.commands[0], env.commands[1], env.commands[2]
        if keycode == glfw.KEY_W:
            vx += CMD_STEP_LIN
        elif keycode == glfw.KEY_S:
            vx -= CMD_STEP_LIN
        elif keycode == glfw.KEY_A:
            vy += CMD_STEP_LIN
        elif keycode == glfw.KEY_D:
            vy -= CMD_STEP_LIN
        elif keycode == glfw.KEY_Q:
            vyaw += CMD_STEP_ANG
        elif keycode == glfw.KEY_E:
            vyaw -= CMD_STEP_ANG
        elif keycode == glfw.KEY_R:
            vx, vy, vyaw = 0.0, 0.0, 0.0
        else:
            return
        env.commands[0] = float(np.clip(vx, *ranges["lin_vel_x"]))
        env.commands[1] = float(np.clip(vy, *ranges["lin_vel_y"]))
        env.commands[2] = float(np.clip(vyaw, *ranges["ang_vel_yaw"]))
        print(
            f"command: vx={env.commands[0]:+.2f} vy={env.commands[1]:+.2f} "
            f"yaw={env.commands[2]:+.2f}"
        )

    return on_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("onnx_model_path", type=str)
    parser.add_argument(
        "--model_path", type=str, default="playground/dcubot/xmls/scene_flat_terrain.xml"
    )
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--symmetric_trained", action="store_true",
        help="policy trained with runner.py --symmetric_policy",
    )
    parser.add_argument(
        "--random_yaw", action=argparse.BooleanOptionalAction, default=True,
        help="random initial facing per env (default on); --no-random_yaw for all facing the same way",
    )
    parser.add_argument(
        "--arrows", action=argparse.BooleanOptionalAction, default=False,
        help="command-direction arrow above each env (default off); --arrows to turn on",
    )
    parser.add_argument(
        "--interactive", action="store_true",
        help="drive env 0's command with the keyboard instead of a random one "
        "(W/S=lin_vel_x, A/D=lin_vel_y, Q/E=ang_vel_yaw, R=zero); forces --random_yaw off",
    )
    for name in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
        parser.add_argument(
            f"--{name}", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
            help=f"command range to sample {name} from (default: joystick.py's); "
            "match the range the policy was trained on",
        )
    args = parser.parse_args()

    config = default_config()
    ranges = {
        name: getattr(args, name) or list(getattr(config, name))
        for name in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw")
    }
    envs = make_envs(
        args.model_path, args.onnx_model_path, args.num_envs, args.seed, ranges,
        args.symmetric_trained, random_yaw=args.random_yaw and not args.interactive,
    )
    max_planar_speed = float(np.hypot(
        max(abs(ranges["lin_vel_x"][0]), abs(ranges["lin_vel_x"][1])),
        max(abs(ranges["lin_vel_y"][0]), abs(ranges["lin_vel_y"][1])),
    ))

    key_callback = None
    if args.interactive:
        envs[0].commands[0], envs[0].commands[1], envs[0].commands[2] = 0.0, 0.0, 0.0
        key_callback = _make_key_callback(envs[0], ranges)
        print("interactive: W/S=lin_vel_x, A/D=lin_vel_y, Q/E=ang_vel_yaw, R=zero")

    scene_option = mujoco.MjvOption()
    perturb = mujoco.MjvPerturb()

    with mujoco.viewer.launch_passive(
        envs[0].model, envs[0].data, key_callback=key_callback
    ) as viewer:
        counter = 0
        while viewer.is_running():
            counter += 1
            step_envs(envs)
            maybe_act(envs, counter)

            viewer.user_scn.ngeom = 0
            for infer in envs[1:]:
                mujoco.mjv_addGeoms(
                    infer.model, infer.data, scene_option, perturb,
                    mujoco.mjtCatBit.mjCAT_ALL, viewer.user_scn,
                )
            if args.arrows:
                _add_command_arrows(envs, max_planar_speed, viewer.user_scn)
            viewer.sync()


if __name__ == "__main__":
    main()

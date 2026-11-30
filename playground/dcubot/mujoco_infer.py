import mujoco
import pickle
import numpy as np
import mujoco
import mujoco.viewer
import time
import argparse
import glob
import os
import sys
from pathlib import Path
from playground.common.onnx_infer import OnnxInfer

from playground.dcubot.mujoco_infer_base import MJInferBase
from playground.dcubot.symmetry import SymmetricPolicy
from playground.dcubot.joystick import default_config
from playground.dcubot import policy_constants

# hardware/joint_log.py is on the Pi-importable side of the repo (pure
# stdlib) -- reused here so a sim log and a hardware/pi/policy_runner.py
# log of the same command share one CSV schema, see
# scripts/analyze_joint_tracking.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "hardware"))
from joint_log import JointLogWriter  # noqa: E402

USE_MOTOR_SPEED_LIMITS = True


class MjInfer(MJInferBase):
    def __init__(self, model_path: str, onnx_model_path: str, standing: bool,
                 shared_model=None, shared_policy=None):
        super().__init__(model_path, shared_model=shared_model)

        self.standing = standing
        self.head_control_mode = self.standing

        # Params
        self.linearVelocityScale = 1.0
        self.angularVelocityScale = 1.0
        self.dof_pos_scale = 1.0
        self.dof_vel_scale = policy_constants.DOF_VEL_SCALE
        self.action_scale = policy_constants.ACTION_SCALE

        # shared_policy: see MJInferBase's shared_model docstring -- same
        # idea, the ONNX session is stateless w.r.t. which env calls it.
        self.policy = shared_policy if shared_policy is not None else OnnxInfer(onnx_model_path, awd=True)
        self.watch_dir = None
        self.logger = None  # set from outside (main()) if --log is given
        self.fix_neck = False  # CHANGES #23: policies from long18 on ignore the neck action
        self.neck_index = self.actuator_names.index("neck_pitch")
        # Heading hold (0 = off): with no turn or strafe command, add a yaw
        # command gain * (held heading - IMU heading), clipped to the turn
        # range, so slow yaw drift is corrected. A turn or strafe command moves
        # the held heading instead (the cur5 policy spins if asked to turn
        # while strafing).
        self.heading_gain = 0.0
        self.heading_target = None
        self._imu_id = self.model.site("imu").id
        self._loaded_onnx = onnx_model_path

        # Arrow keys jump to the ends of the trained command ranges.
        config = default_config()
        self.COMMANDS_RANGE_X = list(config.lin_vel_x)
        self.COMMANDS_RANGE_Y = list(config.lin_vel_y)
        self.COMMANDS_RANGE_THETA = list(config.ang_vel_yaw)

        self.NECK_PITCH_RANGE = [-0.34, 1.1]
        self.HEAD_PITCH_RANGE = [-0.78, 0.78]
        self.HEAD_YAW_RANGE = [-1.5, 1.5]

        self.last_action = np.zeros(self.num_dofs)
        self.last_last_action = np.zeros(self.num_dofs)
        self.last_last_last_action = np.zeros(self.num_dofs)
        # DCUBOT has no head_roll: [lin_x, lin_y, ang, neck_pitch, head_pitch, head_yaw]
        self.commands = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        self.saved_obs = []

        self.max_motor_velocity = policy_constants.MAX_MOTOR_VELOCITY

        self.phase_frequency_factor = 1.0
        # Must match joystick.py: gait clock period and its step counter
        # (one increment per policy step, obs at step n uses gait_step=n).
        self.gait_period = config.gait_period
        self.gait_step = 0

        print(f"joint names: {self.joint_names}")
        print(f"actuator names: {self.actuator_names}")
        print(f"backlash joint names: {self.backlash_joint_names}")
        # print(f"actual joints idx: {self.get_actual_joints_idx()}")

    def _gait_phase(self):
        # joystick.py: [cos, sin], running every step regardless of command.
        dt = self.sim_dt * self.decimation
        phase = (self.gait_step * dt / self.gait_period) % 1.0
        return np.array([np.cos(2 * np.pi * phase), np.sin(2 * np.pi * phase)])

    def policy_command(self, data):
        """The command fed to the policy: self.commands, plus heading hold."""
        command = list(self.commands)
        if self.heading_gain <= 0:
            return command
        rot = data.site_xmat[self._imu_id].reshape(3, 3)
        heading = np.arctan2(rot[1, 0], rot[0, 0])
        if self.heading_target is None or command[1] != 0.0 or command[2] != 0.0:
            self.heading_target = heading
            return command
        error = np.arctan2(
            np.sin(self.heading_target - heading), np.cos(self.heading_target - heading)
        )
        command[2] = float(np.clip(
            self.heading_gain * error, *self.COMMANDS_RANGE_THETA
        ))
        return command

    def get_obs(
        self,
        data,
        command,  # , qvel_history, qpos_error_history, gravity_history
    ):
        gyro = self.get_gyro(data)
        # No +1.3 x-offset: joystick.py's `accelerometer.at[0].set(...)` result
        # is discarded (JAX arrays are immutable), so the policy was trained
        # on the raw accelerometer.
        accelerometer = self.get_accelerometer(data)

        joint_angles = self.get_actuator_joints_qpos(data.qpos)
        joint_vel = self.get_actuator_joints_qvel(data.qvel)

        contacts = self.get_feet_contacts(data)

        obs = np.concatenate(
            [
                gyro,
                accelerometer,
                command,
                joint_angles - self.default_actuator,
                joint_vel * self.dof_vel_scale,
                self.last_action,
                self.last_last_action,
                self.last_last_last_action,
                self.motor_targets,
                contacts,
                self._gait_phase(),
            ]
        )
        self.gait_step += 1

        return obs

    def key_callback(self, keycode):
        print(f"key: {keycode}")
        if keycode == 72:  # h
            self.head_control_mode = not self.head_control_mode
        lin_vel_x = 0
        lin_vel_y = 0
        ang_vel = 0
        if not self.head_control_mode:
            if keycode == 265:  # arrow up
                lin_vel_x = self.COMMANDS_RANGE_X[1]
            if keycode == 264:  # arrow down
                lin_vel_x = self.COMMANDS_RANGE_X[0]
            if keycode == 263:  # arrow left
                lin_vel_y = self.COMMANDS_RANGE_Y[1]
            if keycode == 262:  # arrow right
                lin_vel_y = self.COMMANDS_RANGE_Y[0]
            if keycode == 81:  # q
                ang_vel = self.COMMANDS_RANGE_THETA[1]
            if keycode == 69:  # e
                ang_vel = self.COMMANDS_RANGE_THETA[0]
            if keycode == 80:  # p
                self.phase_frequency_factor += 0.1
            if keycode == 59:  # m
                self.phase_frequency_factor -= 0.1
        else:
            neck_pitch = 0
            head_pitch = 0
            head_yaw = 0
            if keycode == 265:  # arrow up
                head_pitch = self.NECK_PITCH_RANGE[1]
            if keycode == 264:  # arrow down
                head_pitch = self.NECK_PITCH_RANGE[0]
            if keycode == 263:  # arrow left
                head_yaw = self.HEAD_YAW_RANGE[1]
            if keycode == 262:  # arrow right
                head_yaw = self.HEAD_YAW_RANGE[0]

            self.commands[3] = neck_pitch
            self.commands[4] = head_pitch
            self.commands[5] = head_yaw

        self.commands[0] = lin_vel_x
        self.commands[1] = lin_vel_y
        self.commands[2] = ang_vel

    def _latest_onnx(self):
        files = glob.glob(os.path.join(self.watch_dir, "*.onnx"))
        return max(files, key=os.path.getmtime) if files else None

    def _maybe_reload_policy(self):
        """--watch_dir: when training writes a newer checkpoint, swap the policy
        and restart the robot from the home pose so you see the new behavior."""
        latest = self._latest_onnx()
        if latest is None or latest == self._loaded_onnx:
            return
        try:
            policy = OnnxInfer(latest, awd=True)
        except Exception as e:  # file may still be mid-write; retry next poll
            print(f"(waiting for {os.path.basename(latest)}: {e})")
            return
        self.policy = policy
        self._loaded_onnx = latest
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.last_action = np.zeros(self.num_dofs)
        self.last_last_action = np.zeros(self.num_dofs)
        self.last_last_last_action = np.zeros(self.num_dofs)
        self.motor_targets = self.default_actuator.copy()
        self.prev_motor_targets = self.default_actuator.copy()
        self.gait_step = 0
        print(f"[reloaded] {os.path.basename(latest)}")

    def run(self):
        try:
            with mujoco.viewer.launch_passive(
                self.model,
                self.data,
                show_left_ui=True,
                show_right_ui=True,
                key_callback=self.key_callback,
            ) as viewer:
                # Show joint axes/actuator so joint articulation is visible
                # even though the servo/motor meshes are not modeled.
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = True
                self.model.vis.scale.jointlength = 0.05
                self.model.vis.scale.jointwidth = 0.015
                print(
                    "keys: up/down = forward/back, left/right = strafe, q/e = turn "
                    f"left/right, any other key (e.g. space) = stop | ranges x "
                    f"{self.COMMANDS_RANGE_X} y {self.COMMANDS_RANGE_Y} yaw "
                    f"{self.COMMANDS_RANGE_THETA}"
                )
                counter = 0
                last_poll = 0.0
                while True:

                    step_start = time.time()
                    if self.watch_dir and step_start - last_poll > 2.0:
                        last_poll = step_start
                        self._maybe_reload_policy()

                    mujoco.mj_step(self.model, self.data)

                    counter += 1

                    if counter % self.decimation == 0:
                        obs = self.get_obs(
                            self.data,
                            self.policy_command(self.data),
                        )
                        self.saved_obs.append(obs)
                        action = self.policy.infer(obs)

                        # self.action_filter.push(action)
                        # action = self.action_filter.get_filtered_action()

                        self.last_last_last_action = self.last_last_action.copy()
                        self.last_last_action = self.last_action.copy()
                        self.last_action = action.copy()

                        self.motor_targets = (
                            self.default_actuator + action * self.action_scale
                        )
                        if self.fix_neck:  # CHANGES #23: neck held at home
                            self.motor_targets[self.neck_index] = self.default_actuator[self.neck_index]

                        if USE_MOTOR_SPEED_LIMITS:
                            self.motor_targets = np.clip(
                                self.motor_targets,
                                self.prev_motor_targets
                                - self.max_motor_velocity
                                * (self.sim_dt * self.decimation),
                                self.prev_motor_targets
                                + self.max_motor_velocity
                                * (self.sim_dt * self.decimation),
                            )

                            self.prev_motor_targets = self.motor_targets.copy()

                        # head_targets = self.commands[3:]
                        # self.motor_targets[5:9] = head_targets
                        self.data.ctrl = self.motor_targets.copy()

                        if self.logger is not None:
                            actual = self.get_actuator_joints_qpos(self.data.qpos)
                            self.logger.log(
                                target=dict(zip(self.actuator_names, self.motor_targets.tolist())),
                                actual=dict(zip(self.actuator_names, actual.tolist())),
                                t=counter * self.sim_dt,
                            )

                    viewer.sync()

                    time_until_next_step = self.model.opt.timestep - (
                        time.time() - step_start
                    )
                    if time_until_next_step > 0:
                        time.sleep(time_until_next_step)
        except KeyboardInterrupt:
            pickle.dump(self.saved_obs, open("mujoco_saved_obs.pkl", "wb"))
        finally:
            if self.logger is not None:
                self.logger.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--onnx_model_path", type=str, default=None,
        help="policy to start with; optional when --watch_dir is given (waits for the first .onnx)")
    parser.add_argument(
        "--model_path",
        type=str,
        default="playground/dcubot/xmls/scene_flat_terrain.xml",
    )
    parser.add_argument("--standing", action="store_true", default=False)
    parser.add_argument("--fix_neck", action="store_true", default=False,
                        help="hold neck_pitch at home, ignoring the policy (policies trained with fix_neck, CHANGES #23, i.e. long18 on)")
    parser.add_argument(
        "--watch_dir",
        type=str,
        default=None,
        help="keep the viewer open and hot-swap to the newest .onnx written here",
    )
    parser.add_argument(
        "--vx",
        type=float,
        default=0.0,
        help="starting forward command, m/s (trained range: see joystick.py lin_vel_x). "
        "Arrow keys jump straight to the ends of the trained ranges.",
    )

    parser.add_argument(
        "--symmetric", action="store_true",
        help="average the policy with its left/right mirror image (removes its yaw bias)",
    )
    parser.add_argument(
        "--symmetric_trained", action="store_true",
        help="policy was trained with runner.py --symmetric_policy: rebuild it exactly",
    )
    parser.add_argument(
        "--log", default=None,
        help="CSV path: log every actuator's target/actual position (rad) each "
        "control tick, same schema as hardware/pi/policy_runner.py's --log -- "
        "see scripts/analyze_joint_tracking.py",
    )
    parser.add_argument(
        "--heading_hold", type=float, default=0.0, metavar="K",
        help="hold the heading while no turn command is given: yaw command = "
        "K * heading error (rad/s per rad), clipped to the turn range; 0 = off",
    )
    for name in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
        parser.add_argument(
            f"--{name}", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
            help=f"key command range for {name} (default: joystick.py's); "
            "match the range the policy was trained on",
        )

    args = parser.parse_args()

    onnx_path = args.onnx_model_path
    if onnx_path is None:
        if not args.watch_dir:
            parser.error("give -o <policy.onnx> or --watch_dir <dir>")
        while True:  # training may not have written its first checkpoint yet
            files = glob.glob(os.path.join(args.watch_dir, "*.onnx"))
            if files:
                onnx_path = max(files, key=os.path.getmtime)
                break
            print(f"waiting for the first .onnx in {args.watch_dir} ...")
            time.sleep(10)
    mjinfer = MjInfer(args.model_path, onnx_path, args.standing)
    mjinfer.watch_dir = args.watch_dir
    if args.log:
        mjinfer.logger = JointLogWriter(args.log, mjinfer.actuator_names)
    mjinfer.heading_gain = args.heading_hold
    mjinfer.fix_neck = args.fix_neck
    if args.symmetric or args.symmetric_trained:
        mjinfer.policy = SymmetricPolicy(mjinfer.policy, pre_tanh=args.symmetric_trained)
    for name, attr in (("lin_vel_x", "COMMANDS_RANGE_X"), ("lin_vel_y", "COMMANDS_RANGE_Y"),
                       ("ang_vel_yaw", "COMMANDS_RANGE_THETA")):
        if getattr(args, name) is not None:
            setattr(mjinfer, attr, list(getattr(args, name)))
    mjinfer.commands[0] = args.vx
    mjinfer.run()

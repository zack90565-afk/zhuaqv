"""抓取状态机与末端执行器协同控制。

输入:
- MuJoCo 模型与数据、左臂控制器、抓手硬件接口和抓取阶段参数。
- 外环提供的预抓取位姿与日志回调。

输出:
- 按阶段推进的抓取动作执行结果。
- 夹爪、腕部和接触监测相关的调试信息。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from ..planning.global_joint_planner import JointSpaceCollisionChecker
from ..planning.global_joint_planner import solve_pose_goal_joint
from ..runtime.csv_run_logger import rotation_matrix_to_quaternion
from .mppi_pose_controller import RolloutCostEvaluator
from .mppi_pose_controller import RolloutCostProfile
from .mppi_pose_controller import build_pose_alignment_cost_evaluator
from .mppi_pose_controller import orientation_error
from .mppi_pose_controller import rot6d_to_matrix


LEFT_FINGER_JOINT_NAMES = ["openarm_left_finger_joint1", "openarm_left_finger_joint2"]
LEFT_FINGER_ACTUATOR_NAMES = ["left_finger1_ctrl", "left_finger2_ctrl"]
LEFT_FORCE_SENSOR_NAME = "openarm_left_gripper_force"
LEFT_TORQUE_SENSOR_NAME = "openarm_left_gripper_torque"


def _get_sensor_slice(model, sensor_name):
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
    if sensor_id < 0:
        raise ValueError(f"MuJoCo model is missing sensor '{sensor_name}'.")
    sensor_adr = int(model.sensor_adr[sensor_id])
    sensor_dim = int(model.sensor_dim[sensor_id])
    return sensor_adr, sensor_dim


class LeftGripperHardware:
    """左夹爪硬件接口封装。

    输入:
    - MuJoCo 模型、传感器配置和夹爪控制命令。

    输出:
    - 夹爪开闭状态、传感器读数和执行命令结果。
    """

    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.actuator_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in LEFT_FINGER_ACTUATOR_NAMES
        ]
        self.joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in LEFT_FINGER_JOINT_NAMES
        ]
        if min(self.actuator_ids) < 0 or min(self.joint_ids) < 0:
            raise ValueError("MuJoCo model is missing left gripper joints or actuators.")

        self.q_indices = [int(model.jnt_qposadr[joint_id]) for joint_id in self.joint_ids]
        self.dof_indices = [int(model.jnt_dofadr[joint_id]) for joint_id in self.joint_ids]
        self.q_mins = np.asarray([model.jnt_range[joint_id][0] for joint_id in self.joint_ids], dtype=np.float64)
        self.q_maxs = np.asarray([model.jnt_range[joint_id][1] for joint_id in self.joint_ids], dtype=np.float64)
        self.ctrl_mins = np.asarray([model.actuator_ctrlrange[actuator_id][0] for actuator_id in self.actuator_ids], dtype=np.float64)
        self.ctrl_maxs = np.asarray([model.actuator_ctrlrange[actuator_id][1] for actuator_id in self.actuator_ids], dtype=np.float64)
        self.command_force_ref = 16.0
        self.open_rate_min = 0.015
        self.open_rate_gain = 0.004
        self.open_rate_max = 0.050
        self.close_rate_min = 0.030
        self.close_rate_gain = 0.010
        self.close_rate_max = 0.180
        self.force_sensor_adr, self.force_sensor_dim = _get_sensor_slice(model, LEFT_FORCE_SENSOR_NAME)
        self.torque_sensor_adr, self.torque_sensor_dim = _get_sensor_slice(model, LEFT_TORQUE_SENSOR_NAME)
        self.commanded_aperture = self.get_aperture()

    def get_joint_state(self):
        q = self.data.qpos[self.q_indices].copy()
        dq = self.data.qvel[self.dof_indices].copy()
        return q, dq

    def get_aperture(self):
        q, _ = self.get_joint_state()
        return float(np.sum(q))

    def get_aperture_limits(self):
        return float(np.sum(self.q_mins)), float(np.sum(self.q_maxs))

    def set_aperture_target(self, aperture_value):
        aperture_value = float(np.clip(aperture_value, np.sum(self.ctrl_mins), np.sum(self.ctrl_maxs)))
        self.commanded_aperture = aperture_value
        per_finger = 0.5 * aperture_value
        ctrl_values = np.clip(
            np.asarray([per_finger, per_finger], dtype=np.float64),
            self.ctrl_mins,
            self.ctrl_maxs,
        )
        self.data.ctrl[self.actuator_ids[0]] = ctrl_values[0]
        self.data.ctrl[self.actuator_ids[1]] = ctrl_values[1]

    def set_open_fraction(self, open_fraction):
        open_fraction = float(np.clip(open_fraction, 0.0, 1.0))
        aperture_min = float(np.sum(self.ctrl_mins))
        aperture_max = float(np.sum(self.ctrl_maxs))
        target_aperture = aperture_min + open_fraction * (aperture_max - aperture_min)
        self.set_aperture_target(target_aperture)

    def _step_towards_open_fraction(self, open_fraction, force_value, dt, opening):
        open_fraction = float(np.clip(open_fraction, 0.0, 1.0))
        force_value = abs(float(force_value))
        dt = max(float(dt), 1e-4)
        aperture_min = float(np.sum(self.ctrl_mins))
        aperture_max = float(np.sum(self.ctrl_maxs))
        target_aperture = aperture_min + open_fraction * (aperture_max - aperture_min)
        current_aperture = float(
            np.clip(
                getattr(self, "commanded_aperture", self.get_aperture()),
                aperture_min,
                aperture_max,
            )
        )
        command_force = min(force_value, self.command_force_ref)
        if opening:
            rate = min(self.open_rate_max, self.open_rate_min + self.open_rate_gain * command_force)
        else:
            rate = min(self.close_rate_max, self.close_rate_min + self.close_rate_gain * command_force)
        max_step = rate * dt
        delta = float(np.clip(target_aperture - current_aperture, -max_step, max_step))
        self.set_aperture_target(current_aperture + delta)

    def open_with_force(self, force_value, dt):
        if abs(float(force_value)) >= 0.5 * self.command_force_ref:
            self.set_open_fraction(1.0)
            return
        self._step_towards_open_fraction(1.0, force_value, dt, opening=True)

    def close_with_force(self, force_value, dt):
        self._step_towards_open_fraction(0.0, force_value, dt, opening=False)

    def clear_force(self):
        self.set_aperture_target(self.get_aperture())

    def get_wrench(self):
        force = self.data.sensordata[self.force_sensor_adr : self.force_sensor_adr + self.force_sensor_dim].copy()
        torque = self.data.sensordata[self.torque_sensor_adr : self.torque_sensor_adr + self.torque_sensor_dim].copy()
        return np.concatenate([force, torque], axis=0)


@dataclass
class CartesianTaskController:
    """抓取阶段使用的笛卡尔任务控制器。

    输入:
    - 当前末端位姿、目标位姿、速度和姿态控制参数。

    输出:
    - 供内环执行的关节目标或控制量。
    """

    predictor: object
    q_mins: np.ndarray
    q_maxs: np.ndarray
    model: object = None
    data: object = None
    tcp_body_id: int = -1
    dof_indices: tuple = ()
    jacobian_backend: str = "mujoco"
    damping: float = 0.020
    orientation_weight: float = 0.0
    max_delta_q: float = 0.008
    nullspace_gain: float = 0.72
    position_weights: tuple = (2.8, 2.8, 1.4)
    orientation_fd_eps: float = 1e-4

    @staticmethod
    def orientation_error_vector(current_rot6d, target_rot6d):
        current_rot = rot6d_to_matrix(np.asarray(current_rot6d, dtype=np.float32))[0]
        target_rot = rot6d_to_matrix(np.asarray(target_rot6d, dtype=np.float32))[0]
        rel = target_rot @ current_rot.T
        return 0.5 * np.array(
            [
                rel[2, 1] - rel[1, 2],
                rel[0, 2] - rel[2, 0],
                rel[1, 0] - rel[0, 1],
            ],
            dtype=np.float32,
        )

    def compute_orientation_jacobian(self, q_now, target_rot6d):
        q_now = np.asarray(q_now, dtype=np.float32).reshape(7)
        samples = []
        deltas = []
        for joint_idx in range(7):
            q_plus = q_now.copy()
            q_minus = q_now.copy()
            q_plus[joint_idx] = np.clip(
                q_plus[joint_idx] + float(self.orientation_fd_eps),
                self.q_mins[joint_idx],
                self.q_maxs[joint_idx],
            )
            q_minus[joint_idx] = np.clip(
                q_minus[joint_idx] - float(self.orientation_fd_eps),
                self.q_mins[joint_idx],
                self.q_maxs[joint_idx],
            )
            samples.extend([q_plus, q_minus])
            deltas.append(max(float(q_plus[joint_idx] - q_minus[joint_idx]), 1e-6))

        pose_batch = self.predictor.predict(np.asarray(samples, dtype=np.float32))
        _, rot6d_batch = self.predictor.extract_tcp_pose(pose_batch)
        jacobian = np.zeros((3, 7), dtype=np.float32)
        for joint_idx in range(7):
            rot_plus = rot6d_batch[2 * joint_idx][None, :]
            rot_minus = rot6d_batch[2 * joint_idx + 1][None, :]
            err_plus = self.orientation_error_vector(rot_plus, target_rot6d[None, :])
            err_minus = self.orientation_error_vector(rot_minus, target_rot6d[None, :])
            jacobian[:, joint_idx] = (err_plus - err_minus) / deltas[joint_idx]
        return jacobian

    def compute_joint_target(self, q_now, target_pos, target_rot6d, nominal_q=None):
        q_now = np.asarray(q_now, dtype=np.float32).reshape(7)
        target_pos = np.asarray(target_pos, dtype=np.float32).reshape(3)
        target_rot6d = np.asarray(target_rot6d, dtype=np.float32).reshape(6)

        if self.jacobian_backend == "mujoco" and self.model is not None and self.data is not None and self.tcp_body_id >= 0:
            jacp = np.zeros((3, self.model.nv), dtype=np.float64)
            jacr = np.zeros((3, self.model.nv), dtype=np.float64)
            mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self.tcp_body_id)
            dof_indices = np.asarray(self.dof_indices, dtype=np.int32)
            pos_jacobian = jacp[:, dof_indices].astype(np.float32)
            ori_jacobian = jacr[:, dof_indices].astype(np.float32)
            tcp_pos = self.data.xpos[self.tcp_body_id].copy().astype(np.float32)
            tcp_rot_mat = self.data.xmat[self.tcp_body_id].reshape(3, 3).copy()
            tcp_rot6d = np.concatenate([tcp_rot_mat[:, 0], tcp_rot_mat[:, 1]], axis=0).astype(np.float32)
            ori_error_vec = self.orientation_error_vector(tcp_rot6d[None, :], target_rot6d[None, :])
        else:
            tcp_pos, tcp_rot6d, jacobian = self.predictor.compute_tcp_pose_jacobian(q_now)
            pos_jacobian = jacobian[:3, :]
            ori_error_vec = self.orientation_error_vector(tcp_rot6d[None, :], target_rot6d[None, :])
            ori_jacobian = self.compute_orientation_jacobian(q_now, target_rot6d)
        if float(self.orientation_weight) > 0.0:
            row_weights = np.concatenate(
                [
                    np.asarray(self.position_weights, dtype=np.float32),
                    np.full(3, float(self.orientation_weight), dtype=np.float32),
                ],
                axis=0,
            )
            task_error = np.concatenate(
                [
                    target_pos - tcp_pos,
                    -ori_error_vec,
                ],
                axis=0,
            ).astype(np.float32)
            task_jacobian = np.concatenate([pos_jacobian, ori_jacobian], axis=0)
        else:
            row_weights = np.asarray(self.position_weights, dtype=np.float32)
            task_error = (target_pos - tcp_pos).astype(np.float32)
            task_jacobian = pos_jacobian
        weighted_jacobian = row_weights[:, None] * task_jacobian
        weighted_error = row_weights * task_error

        j_pinv = weighted_jacobian.T @ np.linalg.inv(
            weighted_jacobian @ weighted_jacobian.T + (self.damping ** 2) * np.eye(weighted_jacobian.shape[0], dtype=np.float32)
        )
        delta_q = j_pinv @ weighted_error

        if nominal_q is not None:
            nominal_q = np.asarray(nominal_q, dtype=np.float32).reshape(7)
            null_proj = np.eye(7, dtype=np.float32) - j_pinv @ weighted_jacobian
            delta_q += self.nullspace_gain * (null_proj @ (nominal_q - q_now))

        delta_q = np.clip(delta_q, -self.max_delta_q, self.max_delta_q)
        q_target = np.clip(q_now + delta_q, self.q_mins, self.q_maxs)
        return q_target.astype(np.float32), {
            "tcp_pos": tcp_pos.astype(np.float32),
            "tcp_rot6d": tcp_rot6d.astype(np.float32),
            "task_error_norm": float(np.linalg.norm(task_error)),
            "delta_q_norm": float(np.linalg.norm(delta_q)),
        }


def _execute_arm_segment(
    inner_loop,
    command_interpolator,
    q_target,
    target_dq,
    duration,
    render_callback=None,
    inner_log_callback=None,
):
    q_now, dq_now = inner_loop.get_joint_state()
    command_interpolator.reset(q_now, dq_now)
    segment = command_interpolator.build_segment(next_q=q_target, next_dq=target_dq, duration=duration)
    return inner_loop.step_reference_trajectory(
        segment,
        render_callback=render_callback,
        step_callback=inner_log_callback,
    )


def _hold_arm_with_gripper_force(
    inner_loop,
    gripper,
    hold_q,
    hold_dq,
    duration,
    finger_force,
    finger_aperture_target=None,
    render_callback=None,
    inner_log_callback=None,
):
    hold_q = np.asarray(hold_q, dtype=np.float64)
    hold_dq = np.asarray(hold_dq, dtype=np.float64)
    num_substeps = max(1, int(np.ceil(float(duration) / inner_loop.model.opt.timestep)))
    last_torque = np.zeros(7, dtype=np.float64)
    for substep in range(num_substeps):
        q_actual, dq_actual = inner_loop.get_joint_state()
        last_torque = inner_loop.compute_torque(hold_q, hold_dq)
        if inner_log_callback is not None:
            inner_log_callback(
                {
                    "sim_time": float(inner_loop.data.time),
                    "inner_step": int(substep),
                    "q_ref": hold_q.copy(),
                    "dq_ref": hold_dq.copy(),
                    "q_actual": q_actual.copy(),
                    "dq_actual": dq_actual.copy(),
                    "q_err": (hold_q - q_actual).copy(),
                    "dq_err": (hold_dq - dq_actual).copy(),
                    "tau_cmd": last_torque.copy(),
                }
            )
        inner_loop.apply_torque(last_torque)
        if finger_aperture_target is not None:
            gripper.set_aperture_target(float(finger_aperture_target))
        elif finger_force > 0.0:
            gripper.open_with_force(finger_force, inner_loop.model.opt.timestep)
        elif finger_force < 0.0:
            gripper.close_with_force(-finger_force, inner_loop.model.opt.timestep)
        else:
            gripper.clear_force()
        mujoco.mj_step(inner_loop.model, inner_loop.data)
        if render_callback is not None:
            render_callback()

    q_after, dq_after = inner_loop.get_joint_state()
    return {
        "torque": last_torque.copy(),
        "q_after": q_after,
        "dq_after": dq_after,
        "q_ref": hold_q.copy(),
        "dq_ref": hold_dq.copy(),
    }


def _compute_target_dq(q_now, q_target, duration, dq_clip):
    duration = max(float(duration), 1e-4)
    dq = (np.asarray(q_target, dtype=np.float64) - np.asarray(q_now, dtype=np.float64)) / duration
    return np.clip(dq, -float(dq_clip), float(dq_clip))


def _wrench_metrics(wrench, baseline_wrench):
    wrench = np.asarray(wrench, dtype=np.float64).reshape(6)
    baseline_wrench = np.asarray(baseline_wrench, dtype=np.float64).reshape(6)
    delta = wrench - baseline_wrench
    return {
        "delta": delta,
        "force_norm": float(np.linalg.norm(delta[:3])),
        "torque_norm": float(np.linalg.norm(delta[3:])),
        "delta_fz": float(delta[2]),
    }


def _contact_involves_cube_and_left_fingers(model, data, cube_geom_id):
    if cube_geom_id < 0:
        return False
    for contact_id in range(int(data.ncon)):
        contact = data.contact[contact_id]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if geom1 != cube_geom_id and geom2 != cube_geom_id:
            continue
        other_geom_id = geom2 if geom1 == cube_geom_id else geom1
        other_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom_id) or ""
        if other_name.startswith("openarm_left_left_finger") or other_name.startswith("openarm_left_right_finger"):
            return True
    return False


def _cube_finger_contact_flags(model, data, cube_geom_id):
    left_contact = False
    right_contact = False
    if cube_geom_id < 0:
        return left_contact, right_contact
    for contact_id in range(int(data.ncon)):
        contact = data.contact[contact_id]
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        if geom1 != cube_geom_id and geom2 != cube_geom_id:
            continue
        other_geom_id = geom2 if geom1 == cube_geom_id else geom1
        other_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom_id) or ""
        if other_name.startswith("openarm_left_left_finger"):
            left_contact = True
        elif other_name.startswith("openarm_left_right_finger"):
            right_contact = True
    return left_contact, right_contact


def _run_mppi_envelop_grasp(
    model,
    data,
    predictor,
    inner_loop,
    command_interpolator,
    tcp_body_name,
    q_mins,
    q_maxs,
    logger_callbacks=None,
    render_callback=None,
    hover_q=None,
    hover_transform=None,
    descent_distance=0.030,
    descent_step=0.005,
    lift_distance=0.080,
    lift_step=0.006,
    control_dt=0.03,
    contact_force_threshold=2.0,
    grasp_close_force=8.0,
    grasp_open_force=3.0,
    grasp_open_duration=0.30,
    grasp_close_duration=1.20,
    grasp_hold_velocity_tol=0.002,
    grasp_min_aperture=0.002,
    q_step_clip=0.035,
    dq_clip=1.0,
    solver=None,
):
    if solver is None:
        raise ValueError("The new grasp pipeline requires an MPPI solver instance.")

    logger_callbacks = {} if logger_callbacks is None else dict(logger_callbacks)
    log_outer = logger_callbacks.get("log_outer")
    log_inner_factory = logger_callbacks.get("make_inner_logger")
    phase_step_counter = int(logger_callbacks.get("outer_step_start", 0))

    gripper = LeftGripperHardware(model, data)
    tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tcp_body_name)
    if tcp_body_id < 0:
        raise ValueError(f"MuJoCo model is missing body '{tcp_body_name}'.")
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "grasp_cube")
    cube_initial_pos = data.xpos[cube_body_id].copy() if cube_body_id >= 0 else None
    cube_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "grasp_cube_geom")
    local_collision_checker = JointSpaceCollisionChecker(
        predictor=solver.predictor,
        table_obstacles=[],
        static_robot_points=solver.static_robot_points,
        static_robot_radii=solver.static_robot_radii,
        left_root_pos=solver.left_root_pos,
        left_chain_radii=solver.left_chain_radii,
        tcp_attached_offsets_local=solver.tcp_attached_offsets_local,
        tcp_attached_radii=solver.tcp_attached_radii,
        q_mins=solver.q_mins,
        q_maxs=solver.q_maxs,
    )

    effective_open_force = max(float(grasp_open_force), 8.0)
    effective_grasp_close_force = max(float(grasp_close_force), 42.0)

    def build_direct_grasp_cost_evaluator(
        position_running_weight=420.0,
        position_terminal_weight=4200.0,
        position_axis_weights=(1.0, 1.0, 1.0),
        orientation_running_weight=8.0,
        orientation_terminal_weight=120.0,
        joint_anchor_running_weight=0.0,
        joint_anchor_terminal_weight=0.0,
        action_weight=0.0030,
        smooth_weight=0.0015,
    ):
        return RolloutCostEvaluator(
            RolloutCostProfile(
                name="direct_grasp_descent",
                tracking_mode="pose",
                position_running_weight=float(position_running_weight),
                position_terminal_weight=float(position_terminal_weight),
                position_axis_weights=tuple(float(v) for v in position_axis_weights),
                orientation_running_weight=float(orientation_running_weight),
                orientation_terminal_weight=float(orientation_terminal_weight),
                joint_anchor_running_weight=float(joint_anchor_running_weight),
                joint_anchor_terminal_weight=float(joint_anchor_terminal_weight),
                action_weight=float(action_weight),
                smooth_weight=float(smooth_weight),
                box_weight_scale=0.0,
                box_hard_weight_scale=0.0,
                self_collision_weight=0.0,
                static_collision_weight=0.0,
                self_hard_weight_scale=0.0,
                static_hard_weight_scale=0.0,
                self_hard_clearance_ratio=0.28,
                static_hard_clearance_ratio=0.28,
            )
        )

    def build_grasp_lift_cost_evaluator():
        return RolloutCostEvaluator(
            RolloutCostProfile(
                name="grasp_lift",
                tracking_mode="pose",
                position_running_weight=260.0,
                position_terminal_weight=2600.0,
                orientation_running_weight=8.0,
                orientation_terminal_weight=120.0,
                action_weight=0.0030,
                smooth_weight=0.0020,
                box_weight_scale=0.0,
                box_hard_weight_scale=0.0,
                self_collision_weight=0.20 * 260.0,
                static_collision_weight=0.20 * 260.0,
                self_hard_weight_scale=6.5,
                static_hard_weight_scale=6.5,
                self_hard_clearance_ratio=0.28,
                static_hard_clearance_ratio=0.28,
            )
        )

    def current_tcp_transform():
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = data.xmat[tcp_body_id].reshape(3, 3)
        transform[:3, 3] = data.xpos[tcp_body_id]
        return transform

    def measure_pose_error(current_transform, target_transform):
        current_transform = np.asarray(current_transform, dtype=np.float32)
        target_transform = np.asarray(target_transform, dtype=np.float32)
        pos_err = float(np.linalg.norm(current_transform[:3, 3] - target_transform[:3, 3]))
        current_rot6d = np.concatenate([current_transform[:3, 0], current_transform[:3, 1]], axis=0)[None, :]
        target_rot6d = np.concatenate([target_transform[:3, 0], target_transform[:3, 1]], axis=0)[None, :]
        ori_err_deg = float(np.degrees(orientation_error(current_rot6d, target_rot6d)[0]))
        return pos_err, ori_err_deg

    def pose_is_within_tolerance(current_transform, target_transform, pos_tol, ori_tol_deg):
        pos_err, ori_err_deg = measure_pose_error(current_transform, target_transform)
        return bool(pos_err <= float(pos_tol) and ori_err_deg <= float(ori_tol_deg)), pos_err, ori_err_deg

    def log_outer_state(phase_name, mode_name, q_cmd, dq_cmd, target_transform, tracking_cost=None):
        nonlocal phase_step_counter
        tcp_transform = current_tcp_transform()
        tcp_pos = tcp_transform[:3, 3]
        tcp_quat = rotation_matrix_to_quaternion(tcp_transform[:3, :3])
        target_pos = tcp_pos if target_transform is None else np.asarray(target_transform[:3, 3], dtype=np.float32)
        target_quat = tcp_quat if target_transform is None else rotation_matrix_to_quaternion(target_transform[:3, :3])
        ori_err_deg = float("nan")
        pos_err = float(np.linalg.norm(tcp_pos - target_pos))
        if target_transform is not None:
            tcp_rot6d = np.concatenate([tcp_transform[:3, 0], tcp_transform[:3, 1]], axis=0)[None, :]
            target_rot6d = np.concatenate([target_transform[:3, 0], target_transform[:3, 1]], axis=0)[None, :]
            ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d, target_rot6d)[0]))
        if log_outer is not None:
            q_actual, dq_actual = inner_loop.get_joint_state()
            log_outer(
                sim_time=float(data.time),
                outer_step=phase_step_counter,
                phase=phase_name,
                mode=mode_name,
                replan_flag=False,
                q_cmd=q_cmd,
                dq_cmd=dq_cmd,
                q_actual=q_actual,
                dq_actual=dq_actual,
                tcp_pos=tcp_pos,
                tcp_quat=tcp_quat,
                target_pos=target_pos,
                target_quat=target_quat,
                pos_err=pos_err,
                ori_err_deg=ori_err_deg,
                tracking_cost=tracking_cost,
                action_smooth_cost=None,
                collision_safety_cost=None,
                total_cost=tracking_cost,
            )
        phase_step_counter += 1

    if hover_transform is None:
        hover_transform = current_tcp_transform()
    hover_transform = np.asarray(hover_transform, dtype=np.float32)
    hover_q = inner_loop.get_joint_state()[0].copy() if hover_q is None else np.asarray(hover_q, dtype=np.float64)

    def run_pose_mppi_stage(
        phase_name,
        mode_name,
        target_transform,
        max_steps,
        pos_tol,
        ori_tol_deg,
        hold_steps,
        delta_q_limit_value,
        noise_sigma_value,
        dq_clip_value,
        gripper_mode,
        gripper_aperture=None,
        cost_evaluator=None,
        ik_position_weight=320.0,
        ik_orientation_weight=110.0,
        ik_num_samples=384,
        ik_num_iterations=5,
        num_samples_value=None,
        num_iterations_value=None,
        lock_xy_to_current=False,
        lock_z_to_current=False,
        position_tolerance_mode="xyz",
        collision_checker=local_collision_checker,
    ):
        previous_delta_q_limit = solver.controller.delta_q_limit.copy()
        previous_noise_sigma = solver.controller.noise_sigma.copy()
        previous_num_samples = int(solver.controller.num_samples)
        previous_num_iterations = int(solver.controller.num_iterations)
        previous_cost_evaluator = solver.controller.cost_evaluator
        previous_target_q = None if solver.controller.target_q is None else solver.controller.target_q.copy()
        previous_obstacles = list(solver.controller.table_obstacles)

        solver.controller.table_obstacles = []
        solver.controller.delta_q_limit[:] = float(delta_q_limit_value)
        solver.controller.noise_sigma[:] = float(noise_sigma_value)
        if num_samples_value is not None:
            solver.controller.num_samples = int(num_samples_value)
        if num_iterations_value is not None:
            solver.controller.num_iterations = int(num_iterations_value)
        solver.set_cost_evaluator(build_pose_alignment_cost_evaluator() if cost_evaluator is None else cost_evaluator)
        stage_target_transform = np.asarray(target_transform, dtype=np.float32).copy()
        solver.set_target_transform(stage_target_transform)
        solver.reset_nominal()
        q_init_stage = inner_loop.get_joint_state()[0].copy()
        q_seed, _ = solve_pose_goal_joint(
            predictor=solver.predictor,
            target_transform=stage_target_transform,
            q_mins=solver.q_mins,
            q_maxs=solver.q_maxs,
            init_q=q_init_stage,
            collision_checker=collision_checker,
            num_samples=int(ik_num_samples),
            num_iterations=int(ik_num_iterations),
            position_weight=float(ik_position_weight),
            orientation_weight=float(ik_orientation_weight),
        )
        cost_profile = getattr(getattr(solver.controller, "cost_evaluator", None), "profile", None)
        use_target_joint_anchor = bool(
            cost_profile is not None
            and (
                float(getattr(cost_profile, "joint_anchor_running_weight", 0.0)) > 0.0
                or float(getattr(cost_profile, "joint_anchor_terminal_weight", 0.0)) > 0.0
            )
        )
        solver.set_target_joint(q_seed if use_target_joint_anchor else None)
        solver.prime_nominal_towards_joint(q_init_stage, q_seed)

        reached = False
        hold_counter = 0
        stage_contact = False
        last_debug = {"best_cost": np.nan, "total_cost": np.nan}
        q_after = inner_loop.get_joint_state()[0].copy()
        try:
            for _ in range(max_steps):
                target_transform_loop = stage_target_transform.copy()
                if lock_xy_to_current or lock_z_to_current:
                    tcp_now = current_tcp_transform()
                    if lock_xy_to_current:
                        target_transform_loop[0, 3] = float(tcp_now[0, 3])
                        target_transform_loop[1, 3] = float(tcp_now[1, 3])
                    if lock_z_to_current:
                        target_transform_loop[2, 3] = float(tcp_now[2, 3])
                    solver.set_target_transform(target_transform_loop)
                q_now, _ = inner_loop.get_joint_state()
                if gripper_mode == "open":
                    gripper.open_with_force(effective_open_force, control_dt)
                elif gripper_mode == "close":
                    gripper.close_with_force(effective_grasp_close_force, control_dt)
                elif gripper_mode == "hold" and gripper_aperture is not None:
                    gripper.set_aperture_target(gripper_aperture)

                q_target, last_debug = solver.plan_next_joint_target(q_now)
                target_dq = _compute_target_dq(q_now, q_target, control_dt, dq_clip=min(float(dq_clip), float(dq_clip_value)))
                inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
                inner_debug = _execute_arm_segment(
                    inner_loop=inner_loop,
                    command_interpolator=command_interpolator,
                    q_target=q_target,
                    target_dq=target_dq,
                    duration=control_dt,
                    render_callback=render_callback,
                    inner_log_callback=inner_log_callback,
                )
                q_after = inner_debug["q_after"].copy()
                stage_contact = stage_contact or _contact_involves_cube_and_left_fingers(model, data, cube_geom_id)
                tcp_after = current_tcp_transform()
                tcp_rot6d = np.concatenate([tcp_after[:3, 0], tcp_after[:3, 1]], axis=0)[None, :]
                target_rot6d = np.concatenate([target_transform_loop[:3, 0], target_transform_loop[:3, 1]], axis=0)[None, :]
                pos_err = float(np.linalg.norm(tcp_after[:3, 3] - target_transform_loop[:3, 3]))
                if position_tolerance_mode == "xy":
                    pos_err_for_hold = float(np.linalg.norm(tcp_after[:2, 3] - target_transform_loop[:2, 3]))
                elif position_tolerance_mode == "z":
                    pos_err_for_hold = float(abs(tcp_after[2, 3] - target_transform_loop[2, 3]))
                else:
                    pos_err_for_hold = pos_err
                ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d, target_rot6d)[0]))
                log_outer_state(
                    phase_name=phase_name,
                    mode_name=mode_name,
                    q_cmd=q_target,
                    dq_cmd=target_dq,
                    target_transform=target_transform_loop,
                    tracking_cost=last_debug.get("total_cost"),
                )
                if pos_err_for_hold <= float(pos_tol) and ori_err_deg <= float(ori_tol_deg):
                    hold_counter += 1
                else:
                    hold_counter = 0
                if hold_counter >= int(hold_steps):
                    reached = True
                    break
        finally:
            solver.controller.delta_q_limit[:] = previous_delta_q_limit
            solver.controller.noise_sigma[:] = previous_noise_sigma
            solver.controller.num_samples = previous_num_samples
            solver.controller.num_iterations = previous_num_iterations
            solver.controller.table_obstacles = previous_obstacles
            solver.set_cost_evaluator(previous_cost_evaluator)
            solver.set_target_joint(previous_target_q)

        return {
            "reached": bool(reached),
            "contact_detected": bool(stage_contact),
            "q_after": q_after.copy(),
            "last_debug": dict(last_debug),
            "final_transform": current_tcp_transform(),
        }

    _, gripper_aperture_max = gripper.get_aperture_limits()
    open_aperture_target = max(gripper_aperture_max - 0.0005, 0.0)
    open_aperture_tol = 0.0005
    baseline_wrench_samples = []
    min_open_loops = max(16, int(np.ceil(float(grasp_open_duration) / max(float(control_dt), 1e-4))))
    max_open_duration = max(float(grasp_open_duration), 1.8)
    max_open_loops = max(min_open_loops + 8, int(np.ceil(max_open_duration / max(float(control_dt), 1e-4))))
    for open_idx in range(max_open_loops):
        phase_name = "fsm_pregrasp_open"
        inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
        hold_debug = _hold_arm_with_gripper_force(
            inner_loop=inner_loop,
            gripper=gripper,
            hold_q=hover_q,
            hold_dq=np.zeros(7, dtype=np.float64),
            duration=control_dt,
            finger_force=abs(float(effective_open_force)),
            render_callback=render_callback,
            inner_log_callback=inner_log_callback,
        )
        baseline_wrench_samples.append(gripper.get_wrench())
        log_outer_state(
            phase_name=phase_name,
            mode_name="fsm_open",
            q_cmd=hover_q,
            dq_cmd=np.zeros(7, dtype=np.float64),
            target_transform=hover_transform,
            tracking_cost=None,
        )
        hover_q = hold_debug["q_after"].copy()
        aperture = gripper.get_aperture()
        _, finger_dq = gripper.get_joint_state()
        if (
            open_idx + 1 >= min_open_loops
            and aperture >= open_aperture_target - open_aperture_tol
            and float(np.linalg.norm(finger_dq)) <= 0.008
        ):
            break

    for _ in range(8):
        phase_name = "fsm_pregrasp_open_hold"
        inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
        hold_debug = _hold_arm_with_gripper_force(
            inner_loop=inner_loop,
            gripper=gripper,
            hold_q=hover_q,
            hold_dq=np.zeros(7, dtype=np.float64),
            duration=control_dt,
            finger_force=abs(float(effective_open_force)),
            render_callback=render_callback,
            inner_log_callback=inner_log_callback,
        )
        log_outer_state(
            phase_name=phase_name,
            mode_name="fsm_open_hold",
            q_cmd=hover_q,
            dq_cmd=np.zeros(7, dtype=np.float64),
            target_transform=hover_transform,
            tracking_cost=None,
        )
        hover_q = hold_debug["q_after"].copy()

    baseline_wrench = np.mean(np.asarray(baseline_wrench_samples, dtype=np.float64), axis=0)
    cube_half_height = 0.025
    cube_top_z = None
    if cube_geom_id >= 0:
        cube_half_height = float(model.geom_size[cube_geom_id, 2])

    xy_refine_transform = hover_transform.copy()
    approach_target_transform = hover_transform.copy()
    grasp_target_transform = hover_transform.copy()
    if cube_initial_pos is not None:
        cube_top_z = float(cube_initial_pos[2] + cube_half_height)
        approach_clearance = max(0.010, min(0.014, 0.48 * cube_half_height))
        xy_refine_transform[0, 3] = float(cube_initial_pos[0])
        xy_refine_transform[1, 3] = float(cube_initial_pos[1])
        approach_target_transform[0, 3] = float(cube_initial_pos[0])
        approach_target_transform[1, 3] = float(cube_initial_pos[1])
        grasp_target_transform[0, 3] = float(cube_initial_pos[0])
        grasp_target_transform[1, 3] = float(cube_initial_pos[1])
        grasp_target_transform[2, 3] = float(cube_initial_pos[2] + 0.006)
        # Keep the intermediate touchdown above the cube top so the fingertips do not clip the edge before the final descent.
        approach_target_transform[2, 3] = float(max(cube_top_z + approach_clearance, grasp_target_transform[2, 3] + 0.012))
    else:
        approach_target_transform[2, 3] = float(hover_transform[2, 3] - 0.55 * float(descent_distance))
        grasp_target_transform[2, 3] = float(hover_transform[2, 3] - float(descent_distance))

    xy_refine_pos_tol = 0.0050
    xy_refine_ori_tol_deg = 4.2
    xy_refine_distance = float(np.linalg.norm(xy_refine_transform[:2, 3] - hover_transform[:2, 3]))
    xy_refine_steps = max(90, 20 * int(np.ceil(xy_refine_distance / max(0.0015, float(descent_step)))))
    xy_refine_stage = run_pose_mppi_stage(
        phase_name="fsm_mppi_xy_refine",
        mode_name="fsm_mppi_xy_refine",
        target_transform=xy_refine_transform,
        max_steps=xy_refine_steps,
        pos_tol=xy_refine_pos_tol,
        ori_tol_deg=xy_refine_ori_tol_deg,
        hold_steps=2,
        delta_q_limit_value=min(float(q_step_clip), 0.013),
        noise_sigma_value=0.0024,
        dq_clip_value=0.15,
        gripper_mode="open",
        cost_evaluator=build_direct_grasp_cost_evaluator(
            position_running_weight=920.0,
            position_terminal_weight=12600.0,
            position_axis_weights=(2.2, 2.2, 0.7),
            orientation_running_weight=20.0,
            orientation_terminal_weight=340.0,
            joint_anchor_running_weight=0.2,
            joint_anchor_terminal_weight=2.5,
            action_weight=0.0014,
            smooth_weight=0.0008,
        ),
        ik_position_weight=1380.0,
        ik_orientation_weight=210.0,
        ik_num_samples=640,
        ik_num_iterations=7,
        num_samples_value=448,
        num_iterations_value=5,
        lock_z_to_current=True,
        position_tolerance_mode="xy",
        collision_checker=local_collision_checker,
    )

    contact_detected = bool(xy_refine_stage["contact_detected"])
    refine_transform = xy_refine_stage["final_transform"].copy()
    refine_q = xy_refine_stage["q_after"].copy()

    approach_stage = {
        "reached": False,
        "contact_detected": False,
        "q_after": refine_q.copy(),
        "final_transform": refine_transform.copy(),
    }
    approach_pos_tol = 0.0060
    approach_ori_tol_deg = 4.0
    if xy_refine_stage["reached"]:
        approach_transform = refine_transform.copy()
        approach_transform[:3, :3] = approach_target_transform[:3, :3]
        approach_transform[2, 3] = float(approach_target_transform[2, 3])
        approach_move_distance = abs(float(refine_transform[2, 3] - approach_transform[2, 3]))
        approach_steps = max(120, 24 * int(np.ceil(approach_move_distance / max(0.0015, float(descent_step)))))
        approach_stage = run_pose_mppi_stage(
            phase_name="fsm_mppi_approach",
            mode_name="fsm_mppi_approach",
            target_transform=approach_transform,
            max_steps=approach_steps,
            pos_tol=approach_pos_tol,
            ori_tol_deg=approach_ori_tol_deg,
            hold_steps=2,
            delta_q_limit_value=min(float(q_step_clip), 0.016),
            noise_sigma_value=0.0026,
            dq_clip_value=0.18,
            gripper_mode="open",
            cost_evaluator=build_direct_grasp_cost_evaluator(
                position_running_weight=980.0,
                position_terminal_weight=13800.0,
                position_axis_weights=(2.0, 2.0, 1.0),
                orientation_running_weight=20.0,
                orientation_terminal_weight=340.0,
                joint_anchor_running_weight=0.35,
                joint_anchor_terminal_weight=5.0,
                action_weight=0.0011,
                smooth_weight=0.0006,
            ),
            ik_position_weight=1440.0,
            ik_orientation_weight=210.0,
            ik_num_samples=640,
            ik_num_iterations=7,
            num_samples_value=448,
            num_iterations_value=5,
            position_tolerance_mode="z",
            collision_checker=None,
        )

    contact_detected = bool(contact_detected or approach_stage["contact_detected"])
    approach_transform = approach_stage["final_transform"].copy()
    approach_q = approach_stage["q_after"].copy()
    approach_xy_err = float(np.linalg.norm(approach_transform[:2, 3] - approach_target_transform[:2, 3]))
    approach_z_err = float(abs(approach_transform[2, 3] - approach_target_transform[2, 3]))
    approach_rot6d = np.concatenate([approach_transform[:3, 0], approach_transform[:3, 1]], axis=0)[None, :]
    approach_target_rot6d = np.concatenate([approach_target_transform[:3, 0], approach_target_transform[:3, 1]], axis=0)[None, :]
    approach_ori_err_deg = float(np.degrees(orientation_error(approach_rot6d, approach_target_rot6d)[0]))
    approach_reached = bool(
        approach_stage["reached"]
        or (
            approach_xy_err <= 0.0080
            and approach_z_err <= 0.0075
            and approach_ori_err_deg <= float(approach_ori_tol_deg) + 0.5
        )
    )

    grasp_pos_tol = 0.011
    grasp_ori_tol_deg = 4.0
    grasp_stage = {
        "reached": False,
        "contact_detected": False,
        "q_after": approach_q.copy(),
        "final_transform": approach_transform.copy(),
    }
    if approach_reached:
        # Keep descending on the refined vertical line instead of accepting the residual approach drift as the final target.
        final_grasp_transform = grasp_target_transform.copy()
        grasp_move_distance = abs(float(approach_transform[2, 3] - final_grasp_transform[2, 3]))
        grasp_move_steps = max(120, 24 * int(np.ceil(grasp_move_distance / max(0.0010, float(descent_step)))))
        grasp_stage = run_pose_mppi_stage(
            phase_name="fsm_mppi_grasp",
            mode_name="fsm_mppi_grasp",
            target_transform=final_grasp_transform,
            max_steps=grasp_move_steps,
            pos_tol=grasp_pos_tol,
            ori_tol_deg=grasp_ori_tol_deg,
            hold_steps=3,
            delta_q_limit_value=min(float(q_step_clip), 0.014),
            noise_sigma_value=0.0023,
            dq_clip_value=0.16,
            gripper_mode="open",
            cost_evaluator=build_direct_grasp_cost_evaluator(
                position_running_weight=1040.0,
                position_terminal_weight=15800.0,
                position_axis_weights=(2.6, 2.6, 1.0),
                orientation_running_weight=22.0,
                orientation_terminal_weight=380.0,
                joint_anchor_running_weight=0.55,
                joint_anchor_terminal_weight=8.0,
                action_weight=0.0010,
                smooth_weight=0.0005,
            ),
            ik_position_weight=1560.0,
            ik_orientation_weight=220.0,
            ik_num_samples=640,
            ik_num_iterations=7,
            num_samples_value=576,
            num_iterations_value=6,
            position_tolerance_mode="z",
            collision_checker=None,
        )

    contact_detected = bool(contact_detected or grasp_stage["contact_detected"])
    grasp_transform = grasp_stage["final_transform"].copy()
    grasp_q = grasp_stage["q_after"].copy()
    _, grasp_target_pos_err, grasp_target_ori_err_deg = pose_is_within_tolerance(
        grasp_transform,
        grasp_target_transform,
        pos_tol=grasp_pos_tol,
        ori_tol_deg=grasp_ori_tol_deg,
    )
    grasp_target_xy_err = float(np.linalg.norm(grasp_transform[:2, 3] - grasp_target_transform[:2, 3]))
    grasp_target_z_err = float(abs(grasp_transform[2, 3] - grasp_target_transform[2, 3]))
    grasp_target_reached = bool(
        grasp_target_xy_err <= 0.0065
        and grasp_target_z_err <= 0.0050
        and grasp_target_ori_err_deg <= float(grasp_ori_tol_deg)
    )
    descent_reached = bool(grasp_target_reached)

    grasp_hold_q_ref = grasp_q.copy()
    secure_force_norm = 0.0
    secure_torque_norm = 0.0
    dual_finger_contact = False
    grasp_hold_aperture = None
    close_reached = False
    cube_planar_width = 0.050
    if cube_geom_id >= 0:
        cube_planar_width = 2.0 * float(np.max(model.geom_size[cube_geom_id, :2]))
    grasp_hold_aperture = float(np.clip(cube_planar_width - 0.010, float(grasp_min_aperture), float(gripper_aperture_max)))
    close_loops = max(1, int(np.ceil(float(grasp_close_duration) / max(float(control_dt), 1e-4))))
    if descent_reached:
        for _ in range(close_loops):
            phase_name = "fsm_grasp_close"
            inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
            hold_debug = _hold_arm_with_gripper_force(
                inner_loop=inner_loop,
                gripper=gripper,
                hold_q=grasp_hold_q_ref,
                hold_dq=np.zeros(7, dtype=np.float64),
                duration=control_dt,
                finger_force=0.0,
                finger_aperture_target=grasp_hold_aperture,
                render_callback=render_callback,
                inner_log_callback=inner_log_callback,
            )
            grasp_q = hold_debug["q_after"].copy()
            finger_q, finger_dq = gripper.get_joint_state()
            aperture = float(np.sum(finger_q))
            wrench_metrics = _wrench_metrics(gripper.get_wrench(), baseline_wrench)
            secure_force_norm = wrench_metrics["force_norm"]
            secure_torque_norm = wrench_metrics["torque_norm"]
            left_finger_contact, right_finger_contact = _cube_finger_contact_flags(model, data, cube_geom_id)
            contact_detected = contact_detected or bool(left_finger_contact or right_finger_contact)
            dual_finger_contact = dual_finger_contact or bool(left_finger_contact and right_finger_contact)
            log_outer_state(
                phase_name=phase_name,
                mode_name="fsm_grasp_close",
                q_cmd=grasp_q,
                dq_cmd=np.zeros(7, dtype=np.float64),
                target_transform=grasp_target_transform,
                tracking_cost=abs(aperture - grasp_hold_aperture),
            )
            if aperture < cube_planar_width:
                close_reached = True
                break

    should_lift = bool(descent_reached and close_reached)

    lift_stage = {
        "reached": False,
        "q_after": grasp_q.copy(),
        "final_transform": current_tcp_transform(),
    }
    if should_lift:
        lift_transform = current_tcp_transform().copy()
        lift_vertical_distance = min(float(lift_distance), 0.025)
        lift_transform[2, 3] = float(lift_transform[2, 3] + lift_vertical_distance)
        lift_distance_abs = abs(float(lift_transform[2, 3] - current_tcp_transform()[2, 3]))
        lift_steps = max(40, 6 * int(np.ceil(lift_distance_abs / max(float(lift_step), 1e-4))))
        lift_stage = run_pose_mppi_stage(
            phase_name="fsm_mppi_lift",
            mode_name="fsm_mppi_lift",
            target_transform=lift_transform,
            max_steps=max(lift_steps, 72),
            pos_tol=0.006,
            ori_tol_deg=6.5,
            hold_steps=1,
            delta_q_limit_value=min(float(q_step_clip), 0.026),
            noise_sigma_value=0.006,
            dq_clip_value=0.26,
            gripper_mode="hold" if grasp_hold_aperture is not None else "close",
            gripper_aperture=grasp_hold_aperture,
            cost_evaluator=build_grasp_lift_cost_evaluator(),
        )

    final_transform = current_tcp_transform()
    final_pos = final_transform[:3, 3].copy()
    final_rot6d = np.concatenate([final_transform[:3, 0], final_transform[:3, 1]], axis=0)[None, :]
    hover_rot6d = np.concatenate([hover_transform[:3, 0], hover_transform[:3, 1]], axis=0)[None, :]
    final_ori_err_deg = float(np.degrees(orientation_error(final_rot6d, hover_rot6d)[0]))
    cube_final_pos = data.xpos[cube_body_id].copy() if cube_body_id >= 0 else None
    cube_lift_height = 0.0
    object_lifted = False
    if cube_initial_pos is not None and cube_final_pos is not None:
        cube_lift_height = float(cube_final_pos[2] - cube_initial_pos[2])
        object_lifted = cube_lift_height > 0.010

    return {
        "contact_detected": bool(contact_detected),
        "descent_reached": bool(descent_reached),
        "grasp_success": bool(should_lift and object_lifted),
        "dual_finger_contact": bool(dual_finger_contact),
        "return_reached": bool(lift_stage["reached"]),
        "final_q": inner_loop.get_joint_state()[0].copy(),
        "final_tcp_pos": final_pos,
        "final_ori_err_deg": final_ori_err_deg,
        "secure_force_norm": float(secure_force_norm),
        "secure_torque_norm": float(secure_torque_norm),
        "final_aperture": float(gripper.get_aperture()),
        "grasp_target_pos_err": float(grasp_target_pos_err),
        "grasp_target_xy_err": float(grasp_target_xy_err),
        "grasp_target_z_err": float(grasp_target_z_err),
        "grasp_target_ori_err_deg": float(grasp_target_ori_err_deg),
        "grasp_target_aperture": float(grasp_hold_aperture),
        "xy_refine_reached": bool(xy_refine_stage["reached"]),
        "approach_reached": bool(approach_reached),
        "approach_target_xy_err": float(approach_xy_err),
        "approach_target_z_err": float(approach_z_err),
        "cube_lift_height": float(cube_lift_height),
        "object_lifted": bool(object_lifted),
        "cube_initial_pos": None if cube_initial_pos is None else cube_initial_pos.copy(),
        "cube_final_pos": None if cube_final_pos is None else cube_final_pos.copy(),
        "outer_steps_used": int(phase_step_counter),
    }


def run_guarded_grasp_fsm(
    model,
    data,
    predictor,
    inner_loop,
    command_interpolator,
    tcp_body_name,
    q_mins,
    q_maxs,
    logger_callbacks=None,
    render_callback=None,
    hover_q=None,
    hover_transform=None,
    descent_distance=0.030,
    descent_step=0.005,
    lift_distance=0.080,
    lift_step=0.006,
    control_dt=0.03,
    contact_force_threshold=2.0,
    grasp_close_force=8.0,
    grasp_open_force=3.0,
    grasp_open_duration=0.30,
    grasp_close_duration=1.20,
    grasp_hold_velocity_tol=0.002,
    grasp_min_aperture=0.002,
    q_step_clip=0.035,
    dq_clip=1.0,
    solver=None,
):
    """执行带安全监测的抓取状态机。

    输入:
    - MuJoCo 场景、控制器、抓手接口、日志器和阶段参数。

    输出:
    - 抓取流程是否成功以及各阶段调试信息。
    """

    return _run_mppi_envelop_grasp(
        model=model,
        data=data,
        predictor=predictor,
        inner_loop=inner_loop,
        command_interpolator=command_interpolator,
        tcp_body_name=tcp_body_name,
        q_mins=q_mins,
        q_maxs=q_maxs,
        logger_callbacks=logger_callbacks,
        render_callback=render_callback,
        hover_q=hover_q,
        hover_transform=hover_transform,
        descent_distance=descent_distance,
        descent_step=descent_step,
        lift_distance=lift_distance,
        lift_step=lift_step,
        control_dt=control_dt,
        contact_force_threshold=contact_force_threshold,
        grasp_close_force=grasp_close_force,
        grasp_open_force=grasp_open_force,
        grasp_open_duration=grasp_open_duration,
        grasp_close_duration=grasp_close_duration,
        grasp_hold_velocity_tol=grasp_hold_velocity_tol,
        grasp_min_aperture=grasp_min_aperture,
        q_step_clip=q_step_clip,
        dq_clip=dq_clip,
        solver=solver,
    )

    logger_callbacks = {} if logger_callbacks is None else dict(logger_callbacks)
    log_outer = logger_callbacks.get("log_outer")
    log_inner_factory = logger_callbacks.get("make_inner_logger")
    phase_step_counter = int(logger_callbacks.get("outer_step_start", 0))

    gripper = LeftGripperHardware(model, data)
    tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tcp_body_name)
    if tcp_body_id < 0:
        raise ValueError(f"MuJoCo model is missing body '{tcp_body_name}'.")
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "grasp_cube")
    cube_initial_pos = data.xpos[cube_body_id].copy() if cube_body_id >= 0 else None
    cube_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "grasp_cube_geom")

    task_controller = CartesianTaskController(
        predictor=predictor,
        q_mins=np.asarray(q_mins, dtype=np.float32),
        q_maxs=np.asarray(q_maxs, dtype=np.float32),
        model=model,
        data=data,
        tcp_body_id=tcp_body_id,
        dof_indices=tuple(inner_loop.ids["dof_indices"]),
        jacobian_backend="mujoco",
        damping=0.024,
        orientation_weight=0.0,
        max_delta_q=min(float(q_step_clip), 0.012),
        nullspace_gain=1.05,
        position_weights=(8.0, 8.0, 2.4),
    )

    def current_tcp_transform():
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = data.xmat[tcp_body_id].reshape(3, 3)
        transform[:3, 3] = data.xpos[tcp_body_id]
        return transform

    def log_outer_state(phase_name, mode_name, q_cmd, dq_cmd, target_pos, target_quat, tracking_cost=None):
        nonlocal phase_step_counter
        tcp_transform = current_tcp_transform()
        tcp_pos = tcp_transform[:3, 3]
        tcp_quat = rotation_matrix_to_quaternion(tcp_transform[:3, :3])
        tcp_rot6d = np.concatenate([tcp_transform[:3, 0], tcp_transform[:3, 1]], axis=0)[None, :]
        target_rot = np.eye(3, dtype=np.float32)
        target_rot6d = None
        if target_quat is not None:
            # keep pos/ori logging lightweight; ori_err is evaluated only when a target orientation exists
            target_rot = None
        ori_err_deg = float("nan")
        pos_err = float(np.linalg.norm(tcp_pos - np.asarray(target_pos, dtype=np.float32))) if target_pos is not None else float("nan")
        if hover_transform is not None and target_pos is not None:
            target_rot_mat = hover_transform[:3, :3] if mode_name.startswith("fsm_") else hover_transform[:3, :3]
            target_rot6d = np.concatenate([target_rot_mat[:, 0], target_rot_mat[:, 1]], axis=0)[None, :]
            ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d, target_rot6d)[0]))
        if log_outer is not None:
            q_actual, dq_actual = inner_loop.get_joint_state()
            log_outer(
                sim_time=float(data.time),
                outer_step=phase_step_counter,
                phase=phase_name,
                mode=mode_name,
                replan_flag=False,
                q_cmd=q_cmd,
                dq_cmd=dq_cmd,
                q_actual=q_actual,
                dq_actual=dq_actual,
                tcp_pos=tcp_pos,
                tcp_quat=tcp_quat,
                target_pos=target_pos if target_pos is not None else tcp_pos,
                target_quat=target_quat if target_quat is not None else tcp_quat,
                pos_err=pos_err,
                ori_err_deg=ori_err_deg,
                tracking_cost=tracking_cost,
                action_smooth_cost=None,
                collision_safety_cost=None,
                total_cost=tracking_cost,
            )
        phase_step_counter += 1

    if hover_transform is None:
        hover_transform = current_tcp_transform()
    hover_transform = np.asarray(hover_transform, dtype=np.float32)
    hover_pos = hover_transform[:3, 3].copy()
    hover_rot6d = np.concatenate([hover_transform[:3, 0], hover_transform[:3, 1]], axis=0).astype(np.float32)
    hover_quat = rotation_matrix_to_quaternion(hover_transform[:3, :3])
    hover_q = inner_loop.get_joint_state()[0] if hover_q is None else np.asarray(hover_q, dtype=np.float64)
    hover_anchor_pos = hover_pos.copy()
    if cube_initial_pos is not None:
        hover_anchor_pos[0] = float(cube_initial_pos[0])
        hover_anchor_pos[1] = float(cube_initial_pos[1])

    arm_q_indices = np.asarray(inner_loop.ids["q_indices"], dtype=np.int32)

    def evaluate_joint_candidate(q_candidate, xy_reference):
        q_candidate = np.asarray(q_candidate, dtype=np.float32).reshape(7)
        if model is not None and data is not None and tcp_body_id >= 0:
            qpos_backup = data.qpos.copy()
            qvel_backup = data.qvel.copy()
            act_backup = data.act.copy() if getattr(model, "na", 0) > 0 else None
            data.qpos[arm_q_indices] = q_candidate
            mujoco.mj_forward(model, data)
            candidate_pos = data.xpos[tcp_body_id].copy().astype(np.float32)
            candidate_rot_mat = data.xmat[tcp_body_id].reshape(3, 3).copy()
            candidate_rot6d = np.concatenate([candidate_rot_mat[:, 0], candidate_rot_mat[:, 1]], axis=0)[None, :].astype(np.float32)
            data.qpos[:] = qpos_backup
            data.qvel[:] = qvel_backup
            if act_backup is not None:
                data.act[:] = act_backup
            mujoco.mj_forward(model, data)
        else:
            pose_batch = predictor.predict(q_candidate[None, :])
            tcp_pos_batch, tcp_rot6d_batch = predictor.extract_tcp_pose(pose_batch)
            candidate_pos = tcp_pos_batch[0].astype(np.float32)
            candidate_rot6d = tcp_rot6d_batch[0][None, :].astype(np.float32)
        xy_reference = np.asarray(xy_reference, dtype=np.float32).reshape(2)
        candidate_xy_err = float(np.linalg.norm(candidate_pos[:2] - xy_reference))
        candidate_ori_err_deg = float(np.degrees(orientation_error(candidate_rot6d, hover_rot6d[None, :])[0]))
        return candidate_pos, candidate_rot6d, candidate_xy_err, candidate_ori_err_deg

    def compute_guarded_joint_target(q_now, desired_pos, nominal_q, phase_kind):
        q_now = np.asarray(q_now, dtype=np.float64).reshape(7)
        desired_pos = np.asarray(desired_pos, dtype=np.float32).reshape(3)
        q_raw_target, task_debug = task_controller.compute_joint_target(
            q_now=q_now,
            target_pos=desired_pos,
            target_rot6d=hover_rot6d,
            nominal_q=nominal_q,
        )
        q_raw_target = np.asarray(q_raw_target, dtype=np.float64).reshape(7)
        xy_reference = desired_pos[:2]
        current_pos, _, current_xy_err, current_ori_err_deg = evaluate_joint_candidate(q_now, xy_reference)
        current_z = float(current_pos[2])
        target_z = float(desired_pos[2])
        q_delta = q_raw_target - q_now
        candidate_scales = (1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.12, 0.06)
        if phase_kind == "descent":
            max_xy_err = max(0.020, current_xy_err + 0.0040)
            max_ori_err_deg = max(18.0, current_ori_err_deg + 2.0)
            min_progress = 0.0001
        else:
            max_xy_err = max(0.018, current_xy_err + 0.0030)
            max_ori_err_deg = max(12.5, current_ori_err_deg + 1.2)
            min_progress = 0.0002
        best_result = None
        best_score = np.inf
        for scale in candidate_scales:
            q_trial = np.clip(q_now + float(scale) * q_delta, q_mins, q_maxs)
            trial_pos, _, trial_xy_err, trial_ori_err_deg = evaluate_joint_candidate(q_trial, xy_reference)
            z_progress = current_z - float(trial_pos[2]) if phase_kind == "descent" else float(trial_pos[2]) - current_z
            z_target_err = abs(float(trial_pos[2]) - target_z)
            posture_err = float(np.linalg.norm(q_trial - hover_q))
            if phase_kind == "descent":
                score = 40.0 * z_target_err + 1.4 * trial_xy_err + 0.006 * trial_ori_err_deg + 0.025 * posture_err
            else:
                score = 14.0 * z_target_err + 2.5 * trial_xy_err + 0.02 * trial_ori_err_deg + 0.04 * posture_err
            admissible = (
                trial_xy_err <= max_xy_err
                and trial_ori_err_deg <= max_ori_err_deg
                and z_progress >= min_progress
            )
            if admissible:
                task_debug.update(
                    {
                        "safe_scale": float(scale),
                        "candidate_xy_err": trial_xy_err,
                        "candidate_ori_err_deg": trial_ori_err_deg,
                        "candidate_z_target_err": z_target_err,
                    }
                )
                return q_trial.astype(np.float32), task_debug
            if score < best_score:
                best_result = (q_trial, trial_xy_err, trial_ori_err_deg, z_target_err, float(scale))
                best_score = score

        fallback_q, fallback_xy_err, fallback_ori_err_deg, fallback_z_target_err, fallback_scale = best_result
        task_debug.update(
            {
                "safe_scale": fallback_scale,
                "candidate_xy_err": fallback_xy_err,
                "candidate_ori_err_deg": fallback_ori_err_deg,
                "candidate_z_target_err": fallback_z_target_err,
            }
        )
        return np.asarray(fallback_q, dtype=np.float32), task_debug

    _, gripper_aperture_max = gripper.get_aperture_limits()
    open_aperture_target = max(gripper_aperture_max - 0.004, 0.0)
    open_aperture_tol = 0.0015
    baseline_wrench_samples = []
    open_loops = max(1, int(np.ceil(float(grasp_open_duration) / float(control_dt))))
    max_open_loops = max(open_loops, 12)
    for open_idx in range(max_open_loops):
        phase_name = "fsm_pregrasp_open"
        inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
        hold_debug = _hold_arm_with_gripper_force(
            inner_loop=inner_loop,
            gripper=gripper,
            hold_q=hover_q,
            hold_dq=np.zeros(7, dtype=np.float64),
            duration=control_dt,
            finger_force=abs(float(grasp_open_force)),
            render_callback=render_callback,
            inner_log_callback=inner_log_callback,
        )
        baseline_wrench_samples.append(gripper.get_wrench())
        log_outer_state(
            phase_name=phase_name,
            mode_name="fsm_open",
            q_cmd=hover_q,
            dq_cmd=np.zeros(7, dtype=np.float64),
            target_pos=hover_pos,
            target_quat=hover_quat,
        )
        hover_q = hold_debug["q_after"].copy()
        aperture = gripper.get_aperture()
        _, finger_dq = gripper.get_joint_state()
        if aperture >= open_aperture_target - open_aperture_tol and float(np.linalg.norm(finger_dq)) <= 0.01:
            break

    for baseline_idx in range(4):
        phase_name = "fsm_pregrasp_settle"
        inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
        hold_debug = _hold_arm_with_gripper_force(
            inner_loop=inner_loop,
            gripper=gripper,
            hold_q=hover_q,
            hold_dq=np.zeros(7, dtype=np.float64),
            duration=control_dt,
            finger_force=abs(float(grasp_open_force)),
            render_callback=render_callback,
            inner_log_callback=inner_log_callback,
        )
        baseline_wrench_samples.append(gripper.get_wrench())
        log_outer_state(
            phase_name=phase_name,
            mode_name="fsm_open_settle",
            q_cmd=hover_q,
            dq_cmd=np.zeros(7, dtype=np.float64),
            target_pos=hover_pos,
            target_quat=hover_quat,
        )
        hover_q = hold_debug["q_after"].copy()
    baseline_wrench = np.mean(np.asarray(baseline_wrench_samples, dtype=np.float64), axis=0)
    descent_start_transform = current_tcp_transform()
    descent_start_pos = descent_start_transform[:3, 3].copy()
    descent_target_pos = hover_anchor_pos.copy()
    descent_target_pos[2] = descent_start_pos[2] - float(descent_distance)
    cube_top_z = None if cube_initial_pos is None else float(cube_initial_pos[2] + 0.025)
    force_gate_z = None if cube_top_z is None else float(cube_top_z + 0.018)
    if cube_initial_pos is not None:
        cube_grasp_tcp_z = float(cube_initial_pos[2] + 0.018)
        descent_target_pos[2] = min(descent_target_pos[2], cube_grasp_tcp_z)

    descent_history = []
    contact_detected = False
    descent_reached = False
    effective_descent_distance = max(0.0, float(descent_start_pos[2] - descent_target_pos[2]))
    max_descent_loops = max(72, 10 * int(np.ceil(effective_descent_distance / max(float(descent_step), 1e-4))) + 24)
    for descent_idx in range(max_descent_loops):
        q_now, _ = inner_loop.get_joint_state()
        tcp_transform = current_tcp_transform()
        tcp_pos = tcp_transform[:3, 3].copy()
        desired_pos = hover_anchor_pos.copy()
        desired_pos[2] = max(descent_target_pos[2], tcp_pos[2] - float(descent_step))

        q_target, task_debug = compute_guarded_joint_target(
            q_now=q_now,
            desired_pos=desired_pos,
            nominal_q=hover_q,
            phase_kind="descent",
        )
        target_dq = _compute_target_dq(q_now, q_target, control_dt, dq_clip=min(float(dq_clip), 0.45))
        phase_name = "fsm_descend"
        inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
        inner_debug = _execute_arm_segment(
            inner_loop=inner_loop,
            command_interpolator=command_interpolator,
            q_target=q_target,
            target_dq=target_dq,
            duration=control_dt,
            render_callback=render_callback,
            inner_log_callback=inner_log_callback,
        )
        wrench = gripper.get_wrench()
        wrench_metrics = _wrench_metrics(wrench, baseline_wrench)
        descent_history.append(wrench_metrics["delta_fz"])
        log_outer_state(
            phase_name=phase_name,
            mode_name="fsm_descent",
            q_cmd=q_target,
            dq_cmd=target_dq,
            target_pos=desired_pos,
            target_quat=hover_quat,
            tracking_cost=task_debug["candidate_z_target_err"] + task_debug["candidate_xy_err"] + 0.01 * task_debug["candidate_ori_err_deg"],
        )
        tcp_after = current_tcp_transform()
        pos_after = tcp_after[:3, 3].copy()
        xy_err = float(np.linalg.norm(pos_after[:2] - hover_anchor_pos[:2]))
        z_err = float(abs(pos_after[2] - descent_target_pos[2]))
        if z_err <= 0.0045 and xy_err <= 0.020:
            descent_reached = True
            break
        if _contact_involves_cube_and_left_fingers(model, data, cube_geom_id):
            contact_detected = True
            descent_reached = True
            break
        force_gate_active = force_gate_z is None or pos_after[2] <= force_gate_z
        if force_gate_active and abs(wrench_metrics["delta_fz"]) >= float(contact_force_threshold):
            contact_detected = True
            break
    if not descent_reached:
        tcp_after = current_tcp_transform()
        pos_after = tcp_after[:3, 3].copy()
        descent_reached = bool(
            abs(pos_after[2] - descent_target_pos[2]) <= 0.006
            and float(np.linalg.norm(pos_after[:2] - hover_anchor_pos[:2])) <= 0.020
        )

    grasp_transform = current_tcp_transform()
    grasp_q, _ = inner_loop.get_joint_state()
    close_loops = max(1, int(np.ceil(float(grasp_close_duration) / float(control_dt))))
    grasp_success = False
    secure_force_threshold = 0.08
    secure_torque_threshold = 0.002
    effective_grasp_hold_velocity_tol = max(float(grasp_hold_velocity_tol), 0.05)
    secure_counter = 0
    secure_force_norm = 0.0
    secure_torque_norm = 0.0
    cube_contact_during_close = False
    dual_finger_contact = False
    for close_idx in range(close_loops):
        phase_name = "fsm_grasp_close"
        inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
        hold_debug = _hold_arm_with_gripper_force(
            inner_loop=inner_loop,
            gripper=gripper,
            hold_q=grasp_q,
            hold_dq=np.zeros(7, dtype=np.float64),
            duration=control_dt,
            finger_force=-abs(float(grasp_close_force)),
            render_callback=render_callback,
            inner_log_callback=inner_log_callback,
        )
        finger_q, finger_dq = gripper.get_joint_state()
        aperture = float(np.sum(finger_q))
        wrench_metrics = _wrench_metrics(gripper.get_wrench(), baseline_wrench)
        left_finger_contact, right_finger_contact = _cube_finger_contact_flags(model, data, cube_geom_id)
        cube_contact_now = left_finger_contact or right_finger_contact
        cube_contact_during_close = cube_contact_during_close or cube_contact_now
        dual_finger_contact = dual_finger_contact or (left_finger_contact and right_finger_contact)
        secure_force_norm = wrench_metrics["force_norm"]
        secure_torque_norm = wrench_metrics["torque_norm"]
        log_outer_state(
            phase_name=phase_name,
            mode_name="fsm_grasp_close",
            q_cmd=grasp_q,
            dq_cmd=np.zeros(7, dtype=np.float64),
            target_pos=grasp_transform[:3, 3],
            target_quat=hover_quat,
            tracking_cost=secure_force_norm + secure_torque_norm,
        )
        grasp_q = hold_debug["q_after"].copy()
        finger_speed = float(np.linalg.norm(finger_dq))
        finger_stalled = finger_speed <= effective_grasp_hold_velocity_tol
        aperture_retained = aperture >= max(float(grasp_min_aperture), 0.010)
        wrench_confirmed = (
            secure_torque_norm >= secure_torque_threshold
            or secure_force_norm >= secure_force_threshold
        )
        if close_idx >= 2 and finger_stalled and aperture_retained and wrench_confirmed:
            secure_counter += 1
        else:
            secure_counter = 0
        if dual_finger_contact or (close_idx >= 2 and finger_stalled and aperture_retained and wrench_confirmed):
            grasp_success = True

    contact_detected = contact_detected or cube_contact_during_close

    sink_target_z = float(grasp_transform[2, 3] - (0.020 if dual_finger_contact else 0.012))
    if cube_initial_pos is not None:
        sink_target_z = min(sink_target_z, float(cube_initial_pos[2] + (0.004 if dual_finger_contact else 0.006)))
    sink_loops = 24 if dual_finger_contact else 18
    sink_force_break_threshold = max(6.0, 6.0 * float(contact_force_threshold)) if dual_finger_contact else 2.5 * float(contact_force_threshold)
    for sink_idx in range(sink_loops):
        q_now, _ = inner_loop.get_joint_state()
        tcp_transform = current_tcp_transform()
        tcp_pos = tcp_transform[:3, 3].copy()
        if tcp_pos[2] <= sink_target_z + 0.0015:
            break
        desired_pos = hover_anchor_pos.copy()
        desired_pos[2] = max(sink_target_z, tcp_pos[2] - (0.0045 if dual_finger_contact else 0.0030))
        original_max_delta_q = float(task_controller.max_delta_q)
        task_controller.max_delta_q = min(float(q_step_clip), 0.024 if dual_finger_contact else 0.016)
        try:
            q_target, task_debug = task_controller.compute_joint_target(
                q_now=q_now,
                target_pos=desired_pos,
                target_rot6d=hover_rot6d,
                nominal_q=None if dual_finger_contact else q_now,
            )
        finally:
            task_controller.max_delta_q = original_max_delta_q
        q_target = np.asarray(q_target, dtype=np.float32)
        task_debug = dict(task_debug)
        task_debug["candidate_xy_err"] = float(np.linalg.norm(task_debug["tcp_pos"][:2] - desired_pos[:2]))
        task_debug["candidate_ori_err_deg"] = float(np.degrees(orientation_error(task_debug["tcp_rot6d"][None, :], hover_rot6d[None, :])[0]))
        task_debug["candidate_z_target_err"] = float(abs(task_debug["tcp_pos"][2] - desired_pos[2]))
        target_dq = _compute_target_dq(q_now, q_target, control_dt, dq_clip=min(float(dq_clip), 0.38 if dual_finger_contact else 0.35))
        gripper.close_with_force(grasp_close_force, control_dt)
        phase_name = "fsm_grasp_sink"
        inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
        _execute_arm_segment(
            inner_loop=inner_loop,
            command_interpolator=command_interpolator,
            q_target=q_target,
            target_dq=target_dq,
            duration=control_dt,
            render_callback=render_callback,
            inner_log_callback=inner_log_callback,
        )
        wrench_metrics = _wrench_metrics(gripper.get_wrench(), baseline_wrench)
        log_outer_state(
            phase_name=phase_name,
            mode_name="fsm_grasp_sink",
            q_cmd=q_target,
            dq_cmd=target_dq,
            target_pos=desired_pos,
            target_quat=hover_quat,
            tracking_cost=task_debug["candidate_z_target_err"] + task_debug["candidate_xy_err"] + 0.01 * task_debug["candidate_ori_err_deg"],
        )
        left_finger_contact, right_finger_contact = _cube_finger_contact_flags(model, data, cube_geom_id)
        if left_finger_contact or right_finger_contact:
            cube_contact_during_close = True
            contact_detected = True
        if left_finger_contact and right_finger_contact:
            dual_finger_contact = True
            grasp_success = True
        if abs(wrench_metrics["delta_fz"]) >= sink_force_break_threshold:
            break

    if dual_finger_contact:
        settle_q, _ = inner_loop.get_joint_state()
        settle_loops = max(6, int(np.ceil(0.45 / max(float(control_dt), 1e-4))))
        for settle_idx in range(settle_loops):
            phase_name = "fsm_grasp_settle"
            inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
            hold_debug = _hold_arm_with_gripper_force(
                inner_loop=inner_loop,
                gripper=gripper,
                hold_q=settle_q,
                hold_dq=np.zeros(7, dtype=np.float64),
                duration=control_dt,
                finger_force=-abs(float(grasp_close_force)),
                render_callback=render_callback,
                inner_log_callback=inner_log_callback,
            )
            finger_q, _ = gripper.get_joint_state()
            log_outer_state(
                phase_name=phase_name,
                mode_name="fsm_grasp_settle",
                q_cmd=settle_q,
                dq_cmd=np.zeros(7, dtype=np.float64),
                target_pos=current_tcp_transform()[:3, 3],
                target_quat=hover_quat,
                tracking_cost=float(np.sum(finger_q)),
            )
            settle_q = hold_debug["q_after"].copy()

    if grasp_success and not descent_reached:
        descent_reached = True

    should_lift = bool(grasp_success or dual_finger_contact or cube_contact_during_close)
    lift_start_transform = current_tcp_transform()
    lift_anchor_pos = lift_start_transform[:3, 3].copy()
    lift_target_pos = lift_anchor_pos.copy()
    lift_target_pos[2] = lift_anchor_pos[2] + float(lift_distance)
    return_reached = False
    required_lift_height = max(0.015, min(0.55 * float(lift_distance), 0.025))
    hover_return_distance = abs(float(lift_target_pos[2] - current_tcp_transform()[:3, 3][2]))
    max_lift_loops = 0 if not should_lift else max(18, 3 * int(np.ceil(hover_return_distance / max(float(lift_step), 1e-4))) + 8)
    for lift_idx in range(max_lift_loops):
        q_now, _ = inner_loop.get_joint_state()
        tcp_transform = current_tcp_transform()
        tcp_pos = tcp_transform[:3, 3].copy()
        desired_pos = lift_anchor_pos.copy()
        desired_pos[2] = min(lift_target_pos[2], tcp_pos[2] + float(lift_step))

        q_target, task_debug = compute_guarded_joint_target(
            q_now=q_now,
            desired_pos=desired_pos,
            nominal_q=hover_q,
            phase_kind="lift",
        )
        target_dq = _compute_target_dq(q_now, q_target, control_dt, dq_clip=min(float(dq_clip), 0.50))
        gripper.close_with_force(grasp_close_force, control_dt)
        phase_name = "fsm_lift"
        inner_log_callback = None if log_inner_factory is None else log_inner_factory(phase_name, phase_step_counter)
        inner_debug = _execute_arm_segment(
            inner_loop=inner_loop,
            command_interpolator=command_interpolator,
            q_target=q_target,
            target_dq=target_dq,
            duration=control_dt,
            render_callback=render_callback,
            inner_log_callback=inner_log_callback,
        )
        log_outer_state(
            phase_name=phase_name,
            mode_name="fsm_lift",
            q_cmd=q_target,
            dq_cmd=target_dq,
            target_pos=desired_pos,
            target_quat=hover_quat,
            tracking_cost=task_debug["candidate_z_target_err"] + task_debug["candidate_xy_err"] + 0.01 * task_debug["candidate_ori_err_deg"],
        )
        tcp_after = current_tcp_transform()
        pos_after = tcp_after[:3, 3].copy()
        pos_err = float(np.linalg.norm(pos_after - lift_target_pos.astype(np.float32)))
        tcp_rot6d_after = np.concatenate([tcp_after[:3, 0], tcp_after[:3, 1]], axis=0)[None, :]
        ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d_after, hover_rot6d[None, :])[0]))
        cube_lift_height_now = 0.0
        if cube_initial_pos is not None and cube_body_id >= 0:
            cube_lift_height_now = float(data.xpos[cube_body_id][2] - cube_initial_pos[2])
        if cube_lift_height_now >= required_lift_height:
            return_reached = True
            break
        if pos_err <= 0.008 and ori_err_deg <= 10.0:
            return_reached = True
            break

    final_transform = current_tcp_transform()
    final_pos = final_transform[:3, 3].copy()
    final_rot6d = np.concatenate([final_transform[:3, 0], final_transform[:3, 1]], axis=0)[None, :]
    final_ori_err_deg = float(np.degrees(orientation_error(final_rot6d, hover_rot6d[None, :])[0]))
    cube_final_pos = data.xpos[cube_body_id].copy() if cube_body_id >= 0 else None
    cube_lift_height = 0.0
    object_lifted = False
    if cube_initial_pos is not None and cube_final_pos is not None:
        cube_lift_height = float(cube_final_pos[2] - cube_initial_pos[2])
        object_lifted = cube_lift_height > 0.010
    return {
        "contact_detected": bool(contact_detected),
        "descent_reached": bool(descent_reached),
        "grasp_success": bool(grasp_success and object_lifted),
        "dual_finger_contact": bool(dual_finger_contact),
        "return_reached": bool(return_reached),
        "final_q": inner_loop.get_joint_state()[0].copy(),
        "final_tcp_pos": final_pos,
        "final_ori_err_deg": final_ori_err_deg,
        "secure_force_norm": float(secure_force_norm),
        "secure_torque_norm": float(secure_torque_norm),
        "final_aperture": float(gripper.get_aperture()),
        "cube_lift_height": float(cube_lift_height),
        "object_lifted": bool(object_lifted),
        "cube_initial_pos": None if cube_initial_pos is None else cube_initial_pos.copy(),
        "cube_final_pos": None if cube_final_pos is None else cube_final_pos.copy(),
        "outer_steps_used": int(phase_step_counter),
    }

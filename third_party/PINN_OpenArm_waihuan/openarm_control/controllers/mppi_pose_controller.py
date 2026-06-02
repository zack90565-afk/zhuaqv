"""MPPI 位姿控制与碰撞代价核心模块。

输入:
- MuJoCo 场景、PINN 或 MuJoCo 位姿预测器、目标位姿和采样参数。
- 关节限制、障碍物信息和代价权重配置。

输出:
- MPPI 生成的关节控制序列、代价评估结果和末端位姿求解能力。
- 外环与抓取流程复用的碰撞、姿态和模型加载工具。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ..config import DEFAULT_MPPI_POSE_CONTROLLER_CONFIG
from ..config import MPPIPoseControllerConfig
from ..learning.PINN_train_main import Predictor


ROOT = Path(__file__).resolve().parent
DEFAULT_SCENE = ROOT / "assets" / "mujoco" / "scene.xml"
LEFT_JOINT_NAMES = [f"openarm_left_joint{i}" for i in range(1, 8)]
LEFT_ROOT_BODY_NAME = "openarm_left_link1"
LEFT_TCP_BODY_NAME = "openarm_left_hand_tcp"
LEFT_BODY_NAMES = [f"openarm_left_link{i}" for i in range(2, 8)] + ["openarm_left_hand_tcp"]
TCP_ATTACHED_COLLISION_GEOM_NAMES = [
    "openarm_left_hand_collision",
    "openarm_left_right_finger_collision",
    "openarm_left_left_finger_collision",
]
RIGHT_OBSTACLE_BODIES = [
    "openarm_body_link0",
    "openarm_right_link2",
    "openarm_right_link3",
    "openarm_right_link4",
    "openarm_right_link5",
    "openarm_right_link6",
    "openarm_right_link7",
    "openarm_right_hand_tcp",
]
SELF_COLLISION_PAIRS = [
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (2, 4),
    (2, 5),
    (2, 6),
    (3, 5),
    (3, 6),
    (4, 6),
]
COLLISION_POINT_SAMPLES_PER_SEGMENT = 4
BODY_RADIUS_SCALE = 0.42
MIN_BODY_RADIUS = 0.025
MAX_BODY_RADIUS = 0.09
STATIC_EXTRA_CLEARANCE = 0.025
SELF_EXTRA_CLEARANCE = 0.020
SELF_COLLISION_WEIGHT = 320.0
STATIC_COLLISION_WEIGHT = 260.0


@dataclass
class BoxObstacle:
    """轴对齐盒障碍物描述。

    输入:
    - 盒中心、半尺寸、净空和惩罚权重。

    输出:
    - 供碰撞代价计算复用的障碍物参数对象。
    """

    name: str
    low: np.ndarray
    high: np.ndarray
    clearance: float = 0.08
    weight: float = 220.0


@dataclass
class RolloutCostProfile:
    """MPPI rollout 代价配置。

    输入:
    - 位置、姿态、动作、碰撞等各项权重参数。

    输出:
    - 可被代价评估器直接消费的配置对象。
    """

    name: str
    tracking_mode: str = "pose"
    position_running_weight: float = 40.0
    position_terminal_weight: float = 180.0
    position_axis_weights: tuple = (1.0, 1.0, 1.0)
    orientation_running_weight: float = 18.0
    orientation_terminal_weight: float = 90.0
    joint_running_weight: float = 0.0
    joint_terminal_weight: float = 0.0
    joint_anchor_running_weight: float = 0.0
    joint_anchor_terminal_weight: float = 0.0
    action_weight: float = 0.08
    smooth_weight: float = 0.04
    box_weight_scale: float = 1.0
    box_hard_weight_scale: float = 6.0
    box_hard_clearance_ratio: float = 0.30
    self_collision_weight: float = SELF_COLLISION_WEIGHT
    static_collision_weight: float = STATIC_COLLISION_WEIGHT
    self_extra_clearance: float = SELF_EXTRA_CLEARANCE
    static_extra_clearance: float = STATIC_EXTRA_CLEARANCE
    self_hard_weight_scale: float = 6.0
    static_hard_weight_scale: float = 6.0
    self_hard_clearance_ratio: float = 0.30
    static_hard_clearance_ratio: float = 0.30


def compute_piecewise_penalty(distances, soft_clearance, hard_clearance, soft_weight, hard_weight):
    soft_clearance = np.asarray(soft_clearance, dtype=np.float32)
    hard_clearance = np.asarray(hard_clearance, dtype=np.float32)
    soft_penetration = np.maximum(0.0, soft_clearance - distances)
    hard_penetration = np.maximum(0.0, hard_clearance - distances)
    return (
        float(soft_weight) * (soft_penetration ** 2)
        + float(hard_weight) * (hard_penetration ** 2)
    )


class RolloutCostEvaluator:
    """MPPI rollout 代价评估器。

    输入:
    - 轨迹 rollout、目标位姿、目标关节和障碍物信息。

    输出:
    - 每条 rollout 的总代价以及分项代价。
    """

    def __init__(self, profile: RolloutCostProfile):
        self.profile = profile

    def compute(
        self,
        q_rollouts,
        action_rollouts,
        pose_rollouts,
        predictor,
        target_pos,
        target_rot6d,
        table_obstacles,
        static_robot_points,
        static_robot_radii,
        left_root_pos,
        left_chain_radii,
        tcp_attached_offsets_local,
        tcp_attached_radii,
        target_q=None,
    ):
        num_samples, horizon, _ = q_rollouts.shape

        tcp_pos, tcp_rot6d = predictor.extract_tcp_pose(pose_rollouts.reshape(-1, pose_rollouts.shape[-1]))
        tcp_pos = tcp_pos.reshape(num_samples, horizon, 3)
        tcp_rot6d = tcp_rot6d.reshape(num_samples, horizon, 6)
        sparse_link_points = predictor.extract_link_points(pose_rollouts.reshape(-1, pose_rollouts.shape[-1]))
        chain_points = append_root_to_link_points(sparse_link_points, left_root_pos)
        dense_points, dense_radii = build_dense_collision_points(chain_points, left_chain_radii)

        sparse_link_points = sparse_link_points.reshape(num_samples, horizon, len(LEFT_BODY_NAMES), 3)
        dense_points = dense_points.reshape(num_samples, horizon, dense_points.shape[1], 3)
        dense_radii = dense_radii.astype(np.float32)
        link_radii = left_chain_radii[1:]
        if tcp_attached_offsets_local.size > 0:
            tcp_rot = rot6d_to_matrix(tcp_rot6d.reshape(-1, 6)).reshape(num_samples, horizon, 3, 3)
            attached_offsets = np.einsum("ntij,kj->ntki", tcp_rot, tcp_attached_offsets_local)
            attached_points = tcp_pos[:, :, None, :] + attached_offsets
            dense_points = np.concatenate([dense_points, attached_points], axis=2)
            dense_radii = np.concatenate([dense_radii, tcp_attached_radii.astype(np.float32)], axis=0)
        dense_radii = dense_radii[None, None, :]

        pos_delta = tcp_pos - target_pos[None, None, :]
        pos_error = np.linalg.norm(pos_delta, axis=-1)
        position_axis_weights = np.asarray(self.profile.position_axis_weights, dtype=np.float32).reshape(1, 1, 3)
        weighted_pos_sq = np.sum((pos_delta * position_axis_weights) ** 2, axis=-1)
        ori_error = orientation_error(tcp_rot6d, target_rot6d)
        tracking_cost = np.zeros(num_samples, dtype=np.float32)
        if self.profile.tracking_mode == "joint":
            if target_q is None:
                raise ValueError("Joint-tracking mode requires target_q to be provided.")
            q_error = np.linalg.norm(q_rollouts - target_q[None, None, :], axis=-1)
            tracking_cost += self.profile.joint_running_weight * np.sum(q_error[:, :-1] ** 2, axis=1)
            tracking_cost += self.profile.joint_terminal_weight * q_error[:, -1] ** 2
        else:
            tracking_cost += self.profile.position_running_weight * np.sum(weighted_pos_sq[:, :-1], axis=1)
            tracking_cost += self.profile.position_terminal_weight * weighted_pos_sq[:, -1]
            tracking_cost += self.profile.orientation_running_weight * np.sum(ori_error[:, :-1] ** 2, axis=1)
            tracking_cost += self.profile.orientation_terminal_weight * ori_error[:, -1] ** 2
            if target_q is not None and (
                float(self.profile.joint_anchor_running_weight) > 0.0
                or float(self.profile.joint_anchor_terminal_weight) > 0.0
            ):
                q_error = np.linalg.norm(q_rollouts - target_q[None, None, :], axis=-1)
                tracking_cost += self.profile.joint_anchor_running_weight * np.sum(q_error[:, :-1] ** 2, axis=1)
                tracking_cost += self.profile.joint_anchor_terminal_weight * q_error[:, -1] ** 2

        action_cost = np.sum(action_rollouts ** 2, axis=(1, 2))
        smooth_cost = np.sum(np.diff(action_rollouts, axis=1) ** 2, axis=(1, 2))
        action_smooth_cost = self.profile.action_weight * action_cost + self.profile.smooth_weight * smooth_cost

        collision_safety_cost = np.zeros(num_samples, dtype=np.float32)

        for box in table_obstacles:
            distances = point_aabb_distance(dense_points, box) - dense_radii
            hard_clearance = max(
                0.0,
                float(box.clearance) * float(self.profile.box_hard_clearance_ratio),
            )
            box_penalty = compute_piecewise_penalty(
                distances=distances,
                soft_clearance=float(box.clearance),
                hard_clearance=hard_clearance,
                soft_weight=self.profile.box_weight_scale * float(box.weight),
                hard_weight=self.profile.box_hard_weight_scale * float(box.weight),
            )
            collision_safety_cost += np.sum(box_penalty, axis=(1, 2))

        for i, j in SELF_COLLISION_PAIRS:
            distances = np.linalg.norm(sparse_link_points[:, :, i] - sparse_link_points[:, :, j], axis=-1)
            soft_collision_distance = link_radii[i] + link_radii[j] + float(self.profile.self_extra_clearance)
            hard_collision_distance = (
                link_radii[i]
                + link_radii[j]
                + float(self.profile.self_extra_clearance) * float(self.profile.self_hard_clearance_ratio)
            )
            self_penalty = compute_piecewise_penalty(
                distances=distances,
                soft_clearance=soft_collision_distance,
                hard_clearance=hard_collision_distance,
                soft_weight=self.profile.self_collision_weight,
                hard_weight=self.profile.self_collision_weight * float(self.profile.self_hard_weight_scale),
            )
            collision_safety_cost += np.sum(self_penalty, axis=1)

        static_points = static_robot_points[None, None, :, :]
        static_radii = static_robot_radii[None, None, :]
        left_points = dense_points[:, :, :, None, :]
        distances = np.linalg.norm(left_points - static_points[:, :, None, :, :], axis=-1)
        soft_collision_distance = (
            dense_radii[:, :, :, None]
            + static_radii[:, :, None, :]
            + float(self.profile.static_extra_clearance)
        )
        hard_collision_distance = (
            dense_radii[:, :, :, None]
            + static_radii[:, :, None, :]
            + float(self.profile.static_extra_clearance) * float(self.profile.static_hard_clearance_ratio)
        )
        static_penalty = compute_piecewise_penalty(
            distances=distances,
            soft_clearance=soft_collision_distance,
            hard_clearance=hard_collision_distance,
            soft_weight=self.profile.static_collision_weight,
            hard_weight=self.profile.static_collision_weight * float(self.profile.static_hard_weight_scale),
        )
        collision_safety_cost += np.sum(static_penalty, axis=(1, 2, 3))

        total_cost = tracking_cost + action_smooth_cost + collision_safety_cost
        component_costs = {
            "tracking_cost": tracking_cost.astype(np.float32),
            "action_smooth_cost": action_smooth_cost.astype(np.float32),
            "collision_safety_cost": collision_safety_cost.astype(np.float32),
            "total_cost": total_cost.astype(np.float32),
        }
        return total_cost, pos_error[:, -1], ori_error[:, -1], component_costs


def build_default_cost_evaluator():
    """构建默认位姿跟踪代价评估器。

    输入:
    - 无显式输入，内部使用默认权重。

    输出:
    - 面向通用位姿跟踪的 `RolloutCostEvaluator`。
    """

    return RolloutCostEvaluator(RolloutCostProfile(name="default"))


def build_pose_alignment_cost_evaluator():
    """构建 pose align 阶段代价评估器。

    输入:
    - 无显式输入，内部使用姿态对齐阶段权重。

    输出:
    - 适合末端精对齐的 `RolloutCostEvaluator`。
    """

    return RolloutCostEvaluator(
        RolloutCostProfile(
            name="pose_alignment",
            tracking_mode="pose",
            position_running_weight=150.0,
            position_terminal_weight=920.0,
            orientation_running_weight=28.0,
            orientation_terminal_weight=320.0,
            joint_anchor_running_weight=10.0,
            joint_anchor_terminal_weight=96.0,
            action_weight=0.011,
            smooth_weight=0.006,
            box_weight_scale=0.20,
            box_hard_weight_scale=7.5,
            box_hard_clearance_ratio=0.28,
            self_collision_weight=0.24 * SELF_COLLISION_WEIGHT,
            static_collision_weight=0.24 * STATIC_COLLISION_WEIGHT,
            self_hard_weight_scale=7.5,
            static_hard_weight_scale=7.5,
            self_hard_clearance_ratio=0.28,
            static_hard_clearance_ratio=0.28,
        )
    )


def build_joint_tracking_cost_evaluator():
    """构建关节路径跟踪代价评估器。

    输入:
    - 无显式输入，内部使用关节跟踪阶段权重。

    输出:
    - 面向全局路径跟踪的 `RolloutCostEvaluator`。
    """

    return RolloutCostEvaluator(
        RolloutCostProfile(
            name="joint_waypoint_tracking",
            tracking_mode="joint",
            joint_running_weight=260.0,
            joint_terminal_weight=980.0,
            action_weight=0.016,
            smooth_weight=0.018,
            box_weight_scale=0.16,
            box_hard_weight_scale=8.0,
            box_hard_clearance_ratio=0.26,
            self_collision_weight=0.22 * SELF_COLLISION_WEIGHT,
            static_collision_weight=0.22 * STATIC_COLLISION_WEIGHT,
            self_hard_weight_scale=8.0,
            static_hard_weight_scale=8.0,
            self_hard_clearance_ratio=0.26,
            static_hard_clearance_ratio=0.26,
        )
    )


def build_vertical_descent_cost_evaluator():
    """构建垂直下降阶段的无碰撞 pose tracking 代价评估器。"""

    return RolloutCostEvaluator(
        RolloutCostProfile(
            name="vertical_descent_pose_tracking",
            tracking_mode="pose",
            position_running_weight=220.0,
            position_terminal_weight=1450.0,
            orientation_running_weight=12.0,
            orientation_terminal_weight=120.0,
            action_weight=0.012,
            smooth_weight=0.008,
            box_weight_scale=0.0,
            box_hard_weight_scale=0.0,
            self_collision_weight=0.0,
            static_collision_weight=0.0,
            self_hard_weight_scale=0.0,
            static_hard_weight_scale=0.0,
        )
    )


def build_vertical_lift_cost_evaluator():
    """构建垂直抬升阶段的快速无碰撞 pose tracking 代价评估器。"""

    return RolloutCostEvaluator(
        RolloutCostProfile(
            name="vertical_lift_pose_tracking",
            tracking_mode="pose",
            position_running_weight=280.0,
            position_terminal_weight=1700.0,
            position_axis_weights=(0.9, 0.9, 1.8),
            orientation_running_weight=2.0,
            orientation_terminal_weight=18.0,
            action_weight=0.006,
            smooth_weight=0.004,
            box_weight_scale=0.0,
            box_hard_weight_scale=0.0,
            self_collision_weight=0.0,
            static_collision_weight=0.0,
            self_hard_weight_scale=0.0,
            static_hard_weight_scale=0.0,
        )
    )


class MujocoPosePredictor:
    """基于 MuJoCo 正运动学的位姿预测器。

    输入:
    - 场景 XML 路径和目标关节配置。

    输出:
    - 末端位置与姿态预测，用作 PINN 的本地替代后端。
    """


    def __init__(self, scene_path: Path):
        self.model = load_model_from_path(scene_path)
        self.data = mujoco.MjData(self.model)
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in LEFT_JOINT_NAMES]
        self.qpos_indices = [self.model.jnt_qposadr[joint_id] for joint_id in self.joint_ids]
        self.q_mins = np.asarray([self.model.jnt_range[joint_id][0] for joint_id in self.joint_ids], dtype=np.float32)
        self.q_maxs = np.asarray([self.model.jnt_range[joint_id][1] for joint_id in self.joint_ids], dtype=np.float32)
        self.body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in LEFT_BODY_NAMES]

    def predict(self, q_batch, batch_size=0):
        q_batch = np.asarray(q_batch, dtype=np.float32)
        if q_batch.ndim == 1:
            q_batch = q_batch[None, :]

        outputs = np.zeros((q_batch.shape[0], 69), dtype=np.float32)
        for i, q in enumerate(q_batch):
            self.data.qpos[:] = 0.0
            self.data.qvel[:] = 0.0
            for qpos_index, q_value in zip(self.qpos_indices, q):
                self.data.qpos[qpos_index] = q_value
            mujoco.mj_forward(self.model, self.data)

            row = []
            link1_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "openarm_left_link1")
            link1_rot = self.data.xmat[link1_id].reshape(3, 3)
            row.extend(link1_rot[:, 0])
            row.extend(link1_rot[:, 1])
            for body_id in self.body_ids:
                row.extend(self.data.xpos[body_id])
                rot = self.data.xmat[body_id].reshape(3, 3)
                row.extend(rot[:, 0])
                row.extend(rot[:, 1])
            outputs[i] = np.asarray(row, dtype=np.float32)
        return outputs

    def compute_tcp_pose_jacobian(self, q, eps=1e-4):
        q = np.asarray(q, dtype=np.float32).reshape(7)
        pose = self.predict(q[None, :])[0]
        tcp_pos = pose[60:63].astype(np.float32)
        tcp_rot6d = pose[63:69].astype(np.float32)

        jacobian = np.zeros((9, 7), dtype=np.float32)
        for joint_idx in range(7):
            q_plus = q.copy()
            q_minus = q.copy()
            q_plus[joint_idx] = np.clip(q_plus[joint_idx] + eps, self.q_mins[joint_idx], self.q_maxs[joint_idx])
            q_minus[joint_idx] = np.clip(q_minus[joint_idx] - eps, self.q_mins[joint_idx], self.q_maxs[joint_idx])
            pose_plus = self.predict(q_plus[None, :])[0, 60:69]
            pose_minus = self.predict(q_minus[None, :])[0, 60:69]
            delta = max(float(q_plus[joint_idx] - q_minus[joint_idx]), 1e-6)
            jacobian[:, joint_idx] = ((pose_plus - pose_minus) / delta).astype(np.float32)
        return tcp_pos, tcp_rot6d, jacobian

    @staticmethod
    def split_pose_features(pose_batch):
        return Predictor.split_pose_features(pose_batch)

    @classmethod
    def extract_tcp_pose(cls, pose_batch):
        return Predictor.extract_tcp_pose(pose_batch)

    @classmethod
    def extract_link_points(cls, pose_batch):
        return Predictor.extract_link_points(pose_batch)

    def close(self):
        return None


def normalize(v, eps=1e-8):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def rot6d_to_matrix(rot6d):
    x_raw = rot6d[..., 0:3]
    y_raw = rot6d[..., 3:6]
    x = normalize(x_raw)
    z = normalize(np.cross(x, y_raw))
    y = normalize(np.cross(z, x))
    return np.stack([x, y, z], axis=-1)


def quat_wxyz_to_rot6d(quat_wxyz):
    w, x, y, z = quat_wxyz
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    return np.concatenate([rot[:, 0], rot[:, 1]], axis=0)


def transform_to_pos_rot6d(transform):
    transform = np.asarray(transform, dtype=np.float32)
    if transform.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 transform matrix, got shape {transform.shape}")

    pos = transform[:3, 3].copy()
    rot = transform[:3, :3].copy()
    return pos, np.concatenate([rot[:, 0], rot[:, 1]], axis=0).astype(np.float32)


def point_aabb_distance(points, box: BoxObstacle):
    clamped = np.clip(points, box.low, box.high)
    return np.linalg.norm(points - clamped, axis=-1)


def collect_body_collision_radii(model, body_names, scale=BODY_RADIUS_SCALE, min_radius=MIN_BODY_RADIUS, max_radius=MAX_BODY_RADIUS):
    radii = []
    for body_name in body_names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            radii.append(min_radius)
            continue

        geom_adr = int(model.body_geomadr[body_id])
        geom_num = int(model.body_geomnum[body_id])
        body_radius = 0.0
        for geom_id in range(geom_adr, geom_adr + geom_num):
            geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if not geom_name.endswith("_collision") and int(model.geom_group[geom_id]) != 3:
                continue
            body_radius = max(body_radius, float(model.geom_rbound[geom_id]))

        if body_radius <= 1e-6:
            body_radius = min_radius / max(scale, 1e-6)
        radii.append(float(np.clip(scale * body_radius, min_radius, max_radius)))
    return np.asarray(radii, dtype=np.float32)


def collect_geom_collision_radii(model, geom_names, scale=BODY_RADIUS_SCALE, min_radius=MIN_BODY_RADIUS, max_radius=MAX_BODY_RADIUS):
    radii = []
    for geom_name in geom_names:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if geom_id < 0:
            radii.append(min_radius)
            continue
        radius = float(np.clip(scale * model.geom_rbound[geom_id], min_radius, max_radius))
        radii.append(radius)
    return np.asarray(radii, dtype=np.float32)


def collect_tcp_attached_collision_offsets(model, data, tcp_body_name, geom_names):
    tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tcp_body_name)
    if tcp_body_id < 0:
        return np.zeros((0, 3), dtype=np.float32)

    tcp_pos = data.xpos[tcp_body_id].copy()
    tcp_rot = data.xmat[tcp_body_id].reshape(3, 3).copy()
    offsets = []
    for geom_name in geom_names:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if geom_id < 0:
            continue
        geom_pos = data.geom_xpos[geom_id].copy()
        offset_local = tcp_rot.T @ (geom_pos - tcp_pos)
        offsets.append(offset_local.astype(np.float32))
    if not offsets:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(offsets, dtype=np.float32)


def append_root_to_link_points(link_points, root_pos):
    root = np.broadcast_to(np.asarray(root_pos, dtype=np.float32), (link_points.shape[0], 1, 3))
    return np.concatenate([root, link_points], axis=1)


def build_dense_collision_points(chain_points, chain_radii, samples_per_segment=COLLISION_POINT_SAMPLES_PER_SEGMENT):
    alphas = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False, dtype=np.float32)
    segment_start = chain_points[:, :-1, None, :]
    segment_end = chain_points[:, 1:, None, :]
    dense_points = segment_start * (1.0 - alphas[None, None, :, None]) + segment_end * alphas[None, None, :, None]
    dense_points = dense_points.reshape(chain_points.shape[0], -1, 3)
    dense_points = np.concatenate([dense_points, chain_points[:, -1:, :]], axis=1)

    segment_radii = np.maximum(chain_radii[:-1], chain_radii[1:])
    dense_radii = np.repeat(segment_radii, samples_per_segment).astype(np.float32)
    dense_radii = np.concatenate([dense_radii, chain_radii[-1:]], axis=0)
    return dense_points, dense_radii


def orientation_error(rot6d_batch, target_rot6d):
    r_current = rot6d_to_matrix(rot6d_batch)
    r_target = rot6d_to_matrix(np.broadcast_to(target_rot6d, rot6d_batch.shape))
    rel = np.einsum("...ji,...jk->...ik", r_target, r_current)
    trace = np.clip(np.trace(rel, axis1=-2, axis2=-1), -1.0, 3.0)
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return np.arccos(cos_theta)


def softmax_weights(costs, temperature):
    shifted = costs - np.min(costs)
    weights = np.exp(-shifted / max(temperature, 1e-6))
    return weights / np.sum(weights)


def set_left_arm_configuration(model, data, q, qpos_indices):
    data.qvel[:] = 0.0
    for qpos_index, q_value in zip(qpos_indices, q):
        data.qpos[qpos_index] = q_value
    mujoco.mj_forward(model, data)


def build_box_obstacle_from_geom(model, data, geom_id, clearance=0.08, weight=220.0):
    geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or f"geom_{geom_id}"
    center = data.geom_xpos[geom_id].copy()
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    half_sizes = model.geom_size[geom_id].copy()
    world_half_extents = np.abs(rotation) @ half_sizes
    return BoxObstacle(
        name=geom_name,
        low=center - world_half_extents,
        high=center + world_half_extents,
        clearance=float(clearance),
        weight=float(weight),
    )


def extract_table_obstacles(model, data):
    boxes = []
    prefixes = ("front_table_", "x_front_table_")
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if geom_name is None or not geom_name.startswith(prefixes):
            continue
        boxes.append(build_box_obstacle_from_geom(model, data, geom_id))
    return boxes


def collect_static_robot_obstacles(model, data):
    points = []
    radii = []
    for body_name in RIGHT_OBSTACLE_BODIES:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            continue

        geom_adr = int(model.body_geomadr[body_id])
        geom_num = int(model.body_geomnum[body_id])
        added = False
        for geom_id in range(geom_adr, geom_adr + geom_num):
            geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if not geom_name.endswith("_collision") and int(model.geom_group[geom_id]) != 3:
                continue
            points.append(data.geom_xpos[geom_id].copy())
            radii.append(float(np.clip(BODY_RADIUS_SCALE * model.geom_rbound[geom_id], MIN_BODY_RADIUS, MAX_BODY_RADIUS)))
            added = True

        if not added:
            points.append(data.xpos[body_id].copy())
            radii.append(0.09 if "body_link0" in body_name else 0.07)
    return np.asarray(points, dtype=np.float32), np.asarray(radii, dtype=np.float32)


def build_predictor(backend, checkpoint_dir, scene_path):
    """按后端类型创建位姿预测器。

    输入:
    - 后端类型、检查点目录和场景路径。

    输出:
    - 可提供 TCP 位姿预测的预测器实例。
    """

    if backend == "trained":
        return Predictor(checkpoint_dir=checkpoint_dir, xml_path=str(scene_path))
    if backend == "mujoco":
        return MujocoPosePredictor(scene_path=scene_path)
    raise ValueError(f"Unsupported predictor backend: {backend}")


def load_model_from_path(scene_path: Path):
    """从场景路径安全加载 MuJoCo 模型。

    输入:
    - 场景 XML 路径。

    输出:
    - `mujoco.MjModel` 实例。
    """

    scene_path = Path(scene_path)
    try:
        return mujoco.MjModel.from_xml_path(str(scene_path))
    except ValueError:
        os.chdir(ROOT)
        try:
            relative_path = scene_path.resolve().relative_to(ROOT)
        except ValueError:
            relative_path = scene_path
        return mujoco.MjModel.from_xml_path(str(relative_path))


class MPPIController:
    """通用 MPPI 控制器。

    输入:
    - 预测器、代价评估器、采样参数和动作限幅。

    输出:
    - 迭代优化后的控制序列及其统计信息。
    """

    def __init__(
        self,
        predictor,
        q_mins,
        q_maxs,
        horizon,
        num_samples,
        num_iterations,
        temperature,
        delta_q_limit,
        noise_sigma,
        target_pos,
        target_rot6d,
        table_obstacles,
        static_robot_points,
        static_robot_radii,
        left_root_pos,
        left_chain_radii,
        tcp_attached_offsets_local,
        tcp_attached_radii,
        cost_evaluator=None,
    ):
        self.predictor = predictor
        self.q_mins = q_mins.astype(np.float32)
        self.q_maxs = q_maxs.astype(np.float32)
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_iterations = num_iterations
        self.temperature = temperature
        self.delta_q_limit = np.asarray(delta_q_limit, dtype=np.float32)
        self.noise_sigma = np.asarray(noise_sigma, dtype=np.float32)
        self.table_obstacles = table_obstacles
        self.static_robot_points = static_robot_points
        self.static_robot_radii = static_robot_radii
        self.left_root_pos = np.asarray(left_root_pos, dtype=np.float32)
        self.left_chain_radii = np.asarray(left_chain_radii, dtype=np.float32)
        self.tcp_attached_offsets_local = np.asarray(tcp_attached_offsets_local, dtype=np.float32)
        self.tcp_attached_radii = np.asarray(tcp_attached_radii, dtype=np.float32)
        self.target_q = None
        self.u_nominal = np.zeros((horizon, 7), dtype=np.float32)
        self.cost_evaluator = cost_evaluator if cost_evaluator is not None else build_default_cost_evaluator()
        self.set_target_pose(target_pos, target_rot6d)

    def set_target_pose(self, target_pos, target_rot6d):
        self.target_pos = np.asarray(target_pos, dtype=np.float32)
        self.target_rot6d = np.asarray(target_rot6d, dtype=np.float32)

    def set_target_transform(self, target_transform):
        target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
        self.set_target_pose(target_pos, target_rot6d)

    def set_target_joint(self, target_q):
        self.target_q = None if target_q is None else np.asarray(target_q, dtype=np.float32).copy()

    def set_cost_evaluator(self, cost_evaluator):
        self.cost_evaluator = cost_evaluator if cost_evaluator is not None else build_default_cost_evaluator()

    def reset_nominal(self):
        self.u_nominal[:] = 0.0

    def prime_nominal_towards_joint(self, q_current, target_q):
        q_current = np.asarray(q_current, dtype=np.float32)
        target_q = np.asarray(target_q, dtype=np.float32)
        remaining = (target_q - q_current).astype(np.float32)
        seeded = np.zeros_like(self.u_nominal, dtype=np.float32)
        for t in range(self.horizon):
            steps_left = max(1, self.horizon - t)
            step_delta = np.clip(
                remaining / float(steps_left),
                -self.delta_q_limit,
                self.delta_q_limit,
            )
            seeded[t] = step_delta
            remaining = remaining - step_delta
        self.u_nominal[:] = seeded

    def prime_nominal_from_joint_path(self, q_current, joint_path):
        q_current = np.asarray(q_current, dtype=np.float32)
        joint_path = np.asarray(joint_path, dtype=np.float32)
        if joint_path.ndim != 2 or joint_path.shape[1] != 7:
            raise ValueError("joint_path must have shape (N, 7).")
        if joint_path.shape[0] == 0:
            self.reset_nominal()
            return

        seeded = np.zeros_like(self.u_nominal, dtype=np.float32)
        q_prev = q_current.copy()
        for t in range(self.horizon):
            q_target = joint_path[min(t, joint_path.shape[0] - 1)]
            step_delta = np.clip(q_target - q_prev, -self.delta_q_limit, self.delta_q_limit)
            seeded[t] = step_delta
            q_prev = np.clip(q_prev + step_delta, self.q_mins, self.q_maxs)
        self.u_nominal[:] = seeded

    def prime_nominal_from_action_bias(self, action_delta, tail_scale=0.75):
        action_delta = np.asarray(action_delta, dtype=np.float32).reshape(7)
        tail_scale = float(np.clip(tail_scale, 0.0, 1.0))
        clipped_delta = np.clip(action_delta, -self.delta_q_limit, self.delta_q_limit)
        seeded = np.zeros_like(self.u_nominal, dtype=np.float32)
        if self.horizon <= 1:
            seeded[0] = clipped_delta
            self.u_nominal[:] = seeded
            return

        for t in range(self.horizon):
            alpha = float(t) / float(self.horizon - 1)
            scale = (1.0 - alpha) + alpha * tail_scale
            seeded[t] = np.clip(scale * clipped_delta, -self.delta_q_limit, self.delta_q_limit)
        self.u_nominal[:] = seeded

    def _rollout_from_actions(self, q_current, action_sequence):
        q_rollout = np.zeros((1, self.horizon, 7), dtype=np.float32)
        q_prev = np.asarray(q_current, dtype=np.float32).copy()
        for t in range(self.horizon):
            q_prev = np.clip(q_prev + action_sequence[t], self.q_mins, self.q_maxs)
            q_rollout[0, t] = q_prev
        pose_rollout = self.predictor.predict(q_rollout.reshape(-1, 7)).reshape(1, self.horizon, -1)
        return q_rollout, pose_rollout

    def _evaluate_action_sequence(self, q_current, action_sequence):
        q_rollout, pose_rollout = self._rollout_from_actions(q_current, action_sequence)
        action_rollout = np.asarray(action_sequence, dtype=np.float32)[None, :, :]
        costs, terminal_pos_error, terminal_ori_error, component_costs = self.cost_evaluator.compute(
            q_rollouts=q_rollout,
            action_rollouts=action_rollout,
            pose_rollouts=pose_rollout,
            predictor=self.predictor,
            target_pos=self.target_pos,
            target_rot6d=self.target_rot6d,
            table_obstacles=self.table_obstacles,
            static_robot_points=self.static_robot_points,
            static_robot_radii=self.static_robot_radii,
            left_root_pos=self.left_root_pos,
            left_chain_radii=self.left_chain_radii,
            tcp_attached_offsets_local=self.tcp_attached_offsets_local,
            tcp_attached_radii=self.tcp_attached_radii,
            target_q=self.target_q,
        )
        return {
            "terminal_pos_error": float(terminal_pos_error[0]),
            "terminal_ori_error": float(terminal_ori_error[0]),
            "tracking_cost": float(component_costs["tracking_cost"][0]),
            "action_smooth_cost": float(component_costs["action_smooth_cost"][0]),
            "collision_safety_cost": float(component_costs["collision_safety_cost"][0]),
            "total_cost": float(component_costs["total_cost"][0]),
        }

    def command(self, q_current):
        q_current = np.asarray(q_current, dtype=np.float32)
        iteration_history = []

        for iteration_idx in range(self.num_iterations):
            noise = np.random.normal(
                loc=0.0,
                scale=self.noise_sigma[None, None, :],
                size=(self.num_samples, self.horizon, 7),
            ).astype(np.float32)
            action_rollouts = np.clip(
                self.u_nominal[None, :, :] + noise,
                -self.delta_q_limit[None, None, :],
                self.delta_q_limit[None, None, :],
            )

            q_rollouts = np.zeros_like(action_rollouts)
            q_prev = np.repeat(q_current[None, :], self.num_samples, axis=0)
            for t in range(self.horizon):
                q_prev = np.clip(q_prev + action_rollouts[:, t, :], self.q_mins, self.q_maxs)
                q_rollouts[:, t, :] = q_prev

            pose_rollouts = self.predictor.predict(q_rollouts.reshape(-1, 7)).reshape(self.num_samples, self.horizon, -1)
            costs, terminal_pos_error, terminal_ori_error, component_costs = self.cost_evaluator.compute(
                q_rollouts=q_rollouts,
                action_rollouts=action_rollouts,
                pose_rollouts=pose_rollouts,
                predictor=self.predictor,
                target_pos=self.target_pos,
                target_rot6d=self.target_rot6d,
                table_obstacles=self.table_obstacles,
                static_robot_points=self.static_robot_points,
                static_robot_radii=self.static_robot_radii,
                left_root_pos=self.left_root_pos,
                left_chain_radii=self.left_chain_radii,
                tcp_attached_offsets_local=self.tcp_attached_offsets_local,
                tcp_attached_radii=self.tcp_attached_radii,
                target_q=self.target_q,
            )

            weights = softmax_weights(costs, self.temperature)
            self.u_nominal += np.sum(weights[:, None, None] * noise, axis=0)
            self.u_nominal = np.clip(self.u_nominal, -self.delta_q_limit[None, :], self.delta_q_limit[None, :])
            weighted_debug = self._evaluate_action_sequence(q_current, self.u_nominal)
            iteration_history.append(
                {
                    "iteration": int(iteration_idx),
                    "tracking_cost": weighted_debug["tracking_cost"],
                    "action_smooth_cost": weighted_debug["action_smooth_cost"],
                    "collision_safety_cost": weighted_debug["collision_safety_cost"],
                    "total_cost": weighted_debug["total_cost"],
                }
            )

        weighted_debug = self._evaluate_action_sequence(q_current, self.u_nominal)
        q_next = np.clip(q_current + self.u_nominal[0], self.q_mins, self.q_maxs)
        debug = {
            "best_cost": float(weighted_debug["total_cost"]),
            "mean_cost": float(np.mean(costs)),
            "terminal_pos_error": float(weighted_debug["terminal_pos_error"]),
            "terminal_ori_error": float(weighted_debug["terminal_ori_error"]),
            "cost_profile": self.cost_evaluator.profile.name,
            "tracking_cost": float(weighted_debug["tracking_cost"]),
            "action_smooth_cost": float(weighted_debug["action_smooth_cost"]),
            "collision_safety_cost": float(weighted_debug["collision_safety_cost"]),
            "total_cost": float(weighted_debug["total_cost"]),
            "cost_history": iteration_history,
        }

        self.u_nominal[:-1] = self.u_nominal[1:]
        self.u_nominal[-1] = 0.0
        return q_next, debug


class MPPIPoseSolver:
    """面向左臂位姿控制的 MPPI 求解器。

    输入:
    - MuJoCo 场景、预测器后端和控制配置。

    输出:
    - 可直接驱动左臂的 MPPI 位姿控制接口。
    """


    def __init__(
        self,
        scene_path=DEFAULT_SCENE,
        checkpoint_dir=ROOT / "openarm_pinn_model",
        predictor_backend="trained",
        horizon=18,
        num_samples=512,
        num_iterations=5,
        temperature=1.2,
        delta_q_limit=None,
        noise_sigma=None,
    ):
        self.scene_path = Path(scene_path).resolve()
        self.model = load_model_from_path(self.scene_path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.predictor = build_predictor(predictor_backend, checkpoint_dir, self.scene_path)
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in LEFT_JOINT_NAMES]
        self.qpos_indices = [self.model.jnt_qposadr[joint_id] for joint_id in self.joint_ids]
        self.q_mins = np.asarray([self.model.jnt_range[joint_id][0] for joint_id in self.joint_ids], dtype=np.float32)
        self.q_maxs = np.asarray([self.model.jnt_range[joint_id][1] for joint_id in self.joint_ids], dtype=np.float32)

        self.table_obstacles = extract_table_obstacles(self.model, self.data)
        self.static_robot_points, self.static_robot_radii = collect_static_robot_obstacles(self.model, self.data)
        self.left_root_pos = self.data.xpos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, LEFT_ROOT_BODY_NAME)].copy()
        self.left_chain_radii = collect_body_collision_radii(self.model, [LEFT_ROOT_BODY_NAME] + LEFT_BODY_NAMES)
        self.tcp_attached_offsets_local = collect_tcp_attached_collision_offsets(
            self.model,
            self.data,
            LEFT_TCP_BODY_NAME,
            TCP_ATTACHED_COLLISION_GEOM_NAMES,
        )
        self.tcp_attached_radii = collect_geom_collision_radii(self.model, TCP_ATTACHED_COLLISION_GEOM_NAMES)

        q_init = current_left_q(self.model, self.data)
        pose_init = self.predictor.predict(q_init[None, :])
        tcp_pos_init, tcp_rot6d_init = self.predictor.extract_tcp_pose(pose_init)

        self.controller = MPPIController(
            predictor=self.predictor,
            q_mins=self.q_mins,
            q_maxs=self.q_maxs,
            horizon=horizon,
            num_samples=num_samples,
            num_iterations=num_iterations,
            temperature=temperature,
            delta_q_limit=delta_q_limit or [0.08] * 7,
            noise_sigma=noise_sigma or [0.04] * 7,
            target_pos=tcp_pos_init[0],
            target_rot6d=tcp_rot6d_init[0],
            table_obstacles=self.table_obstacles,
            static_robot_points=self.static_robot_points,
            static_robot_radii=self.static_robot_radii,
            left_root_pos=self.left_root_pos,
            left_chain_radii=self.left_chain_radii,
            tcp_attached_offsets_local=self.tcp_attached_offsets_local,
            tcp_attached_radii=self.tcp_attached_radii,
            cost_evaluator=build_default_cost_evaluator(),
        )

    def get_current_q(self):
        return current_left_q(self.model, self.data)

    def get_current_tcp_transform(self):
        q_current = self.get_current_q()
        pose = self.predictor.predict(q_current[None, :])
        tcp_pos, tcp_rot6d = self.predictor.extract_tcp_pose(pose)
        rot = rot6d_to_matrix(tcp_rot6d)[0]
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = rot
        transform[:3, 3] = tcp_pos[0]
        return transform

    def set_target_transform(self, target_transform):
        self.controller.set_target_transform(target_transform)

    def set_target_joint(self, target_q):
        self.controller.set_target_joint(target_q)

    def set_cost_evaluator(self, cost_evaluator):
        self.controller.set_cost_evaluator(cost_evaluator)

    def reset_nominal(self):
        self.controller.reset_nominal()

    def prime_nominal_towards_joint(self, q_current, target_q):
        self.controller.prime_nominal_towards_joint(q_current, target_q)

    def prime_nominal_from_joint_path(self, q_current, joint_path):
        self.controller.prime_nominal_from_joint_path(q_current, joint_path)

    def prime_nominal_from_action_bias(self, action_delta, tail_scale=0.75):
        self.controller.prime_nominal_from_action_bias(action_delta, tail_scale=tail_scale)

    def plan_next_joint_target(self, q_current=None):
        if q_current is None:
            q_current = self.get_current_q()
        return self.controller.command(np.asarray(q_current, dtype=np.float32))

    def set_joint_angles(self, q):
        q = np.asarray(q, dtype=np.float32)
        set_left_arm_configuration(self.model, self.data, q, self.qpos_indices)

    def solve(
        self,
        target_transform,
        q_init=None,
        max_steps=180,
        pos_tol=0.015,
        ori_tol_deg=8.0,
        hold_steps=25,
        apply_result=True,
        return_debug=False,
    ):
        target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
        self.controller.set_target_pose(target_pos, target_rot6d)

        if q_init is None:
            q_current = self.get_current_q()
        else:
            q_current = np.asarray(q_init, dtype=np.float32)
            self.set_joint_angles(q_current)

        best_q = q_current.copy()
        best_pos_err = np.inf
        best_ori_err = np.inf
        hold_counter = 0
        history = []
        ori_tol = np.deg2rad(ori_tol_deg)

        for step in range(max_steps):
            q_next, debug = self.controller.command(q_current)
            q_current = q_next
            self.set_joint_angles(q_current)

            pose = self.predictor.predict(q_current[None, :])
            tcp_pos, tcp_rot6d = self.predictor.extract_tcp_pose(pose)
            pos_err = float(np.linalg.norm(tcp_pos[0] - target_pos))
            ori_err = float(orientation_error(tcp_rot6d, target_rot6d)[0])

            history.append(
                {
                    "step": step,
                    "q": q_current.copy(),
                    "pos_err": pos_err,
                    "ori_err_deg": float(np.degrees(ori_err)),
                    "best_cost": debug["best_cost"],
                }
            )

            if pos_err + 0.2 * ori_err < best_pos_err + 0.2 * best_ori_err:
                best_q = q_current.copy()
                best_pos_err = pos_err
                best_ori_err = ori_err

            if pos_err < pos_tol and ori_err < ori_tol:
                hold_counter += 1
            else:
                hold_counter = 0

            if hold_counter >= hold_steps:
                best_q = q_current.copy()
                best_pos_err = pos_err
                best_ori_err = ori_err
                break

        if apply_result:
            self.set_joint_angles(best_q)

        if return_debug:
            return best_q, {
                "target_transform": np.asarray(target_transform, dtype=np.float32),
                "best_pos_err": float(best_pos_err),
                "best_ori_err_deg": float(np.degrees(best_ori_err)),
                "history": history,
            }
        return best_q

    def close(self):
        self.predictor.close()


def solve_tcp_pose(target_transform, q_init=None, **solver_kwargs):
    """求解目标 TCP 位姿对应的关节解。

    输入:
    - 目标 TCP 齐次变换和求解器参数。

    输出:
    - 与目标位姿最接近的关节解。
    """

    solver = MPPIPoseSolver(**solver_kwargs)
    try:
        return solver.solve(target_transform=target_transform, q_init=q_init)
    finally:
        solver.close()


def current_left_q(model, data):
    """读取当前左臂关节角。

    输入:
    - MuJoCo 模型和数据。

    输出:
    - `(7,)` 左臂关节角数组。
    """

    q = np.zeros(7, dtype=np.float32)
    for i, joint_name in enumerate(LEFT_JOINT_NAMES):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        q[i] = data.qpos[model.jnt_qposadr[joint_id]]
    return q


def main(config: MPPIPoseControllerConfig | None = None):
    """按统一配置运行 MPPI 位姿控制调试流程。

    输入:
    - `config`：位姿控制调试配置；为空时使用默认配置。

    输出:
    - 打印控制收敛过程，并在可视化模式下同步渲染 MuJoCo 视图。
    """

    args = DEFAULT_MPPI_POSE_CONTROLLER_CONFIG if config is None else config
    solver = MPPIPoseSolver(
        scene_path=args.scene,
        checkpoint_dir=args.checkpoint_dir,
        predictor_backend=args.predictor_backend,
        horizon=args.horizon,
        num_samples=args.samples,
        num_iterations=args.iterations,
        temperature=args.temperature,
        delta_q_limit=args.delta_q_limit,
        noise_sigma=args.noise_sigma,
    )

    if args.target_transform is not None:
        target_transform = np.asarray(args.target_transform, dtype=np.float32).reshape(4, 4)
    else:
        current_transform = solver.get_current_tcp_transform()
        target_transform = current_transform.copy()
        target_transform[:3, 3] = np.asarray(args.target_pos, dtype=np.float32)
        if args.target_quat is not None:
            wxyz = np.asarray(args.target_quat, dtype=np.float32)
            target_transform[:3, :3] = rot6d_to_matrix(quat_wxyz_to_rot6d(wxyz)[None, :])[0]

    if args.headless:
        q_solution, debug = solver.solve(
            target_transform=target_transform,
            max_steps=args.steps,
            hold_steps=args.hold_steps,
            return_debug=True,
        )
        for item in debug["history"]:
            print(
                f"step={item['step']:03d} pos_err={item['pos_err']:.4f} "
                f"ori_err={item['ori_err_deg']:.2f}deg best_cost={item['best_cost']:.3f}"
            )
        print("q_solution=", q_solution)
    else:
        from mujoco import viewer as mj_viewer

        with mj_viewer.launch_passive(solver.model, solver.data) as viewer:
            q_current = solver.get_current_q()
            solver.controller.set_target_transform(target_transform)
            hold_counter = 0
            target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
            pos_tol = 0.015
            ori_tol = np.deg2rad(8.0)

            for step in range(args.steps):
                if not viewer.is_running():
                    break
                loop_start = time.time()
                q_current, debug = solver.controller.command(q_current)
                solver.set_joint_angles(q_current)
                pose = solver.predictor.predict(q_current[None, :])
                tcp_pos, tcp_rot6d = solver.predictor.extract_tcp_pose(pose)
                pos_err = float(np.linalg.norm(tcp_pos[0] - target_pos))
                ori_err = float(orientation_error(tcp_rot6d, target_rot6d)[0])
                if pos_err < pos_tol and ori_err < ori_tol:
                    hold_counter += 1
                else:
                    hold_counter = 0
                viewer.sync()
                print(
                    f"step={step:03d} pos_err={pos_err:.4f} ori_err={np.degrees(ori_err):.2f}deg "
                    f"best_cost={debug['best_cost']:.3f}"
                )
                if hold_counter >= args.hold_steps:
                    print("Target pose reached and held.")
                    break
                sleep_time = args.dt - (time.time() - loop_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)

    solver.close()


if __name__ == "__main__":
    main()

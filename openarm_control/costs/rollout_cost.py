from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openarm_control.config import DEFAULT_ROLLOUT_COST_TUNING, RolloutCostTuning
from openarm_control.collision.constants import SELF_COLLISION_PAIRS
from openarm_control.collision.geometry import (
    append_root_to_link_points,
    build_dense_collision_points,
    compute_piecewise_penalty,
    point_aabb_distance,
)
from openarm_control.math.pose import express_position_delta, orientation_error, rot6d_to_matrix
from openarm_control.robot.openarm_constants import LEFT_BODY_NAMES

# ============================================================================
# MPPI rollout 代价函数模块
#
# 主要功能：
#   1. 定义不同阶段的 rollout 代价权重；
#   2. 对 MPPI 采样得到的关节轨迹进行目标跟踪代价、动作平滑代价、碰撞安全代价评分；
#   3. 提供预抓取对齐和下降接近两个默认代价配置。
#
# 主要输入：
#   q_rollouts       # np.ndarray(S, H, 7)，S 条采样关节轨迹
#   action_rollouts  # np.ndarray(S, H, 7)，S 条采样动作序列
#   pose_rollouts    # np.ndarray(S, H, F)，PINN 预测的链节/TCP 位姿特征
#   target_pos       # np.ndarray(3,)，目标 TCP 位置
#   target_rot6d     # np.ndarray(6,)，目标 TCP 姿态 6D 表示
#
# 主要输出：
#   total_cost              # np.ndarray(S,)，每条 rollout 总代价
#   terminal_pos_error      # np.ndarray(S,)，终端位置误差
#   terminal_ori_error      # np.ndarray(S,)，终端姿态误差，单位 rad
#   component_costs         # dict，分项代价
#
# 调用示例：
#   evaluator = build_pose_alignment_cost_evaluator()
#   costs, pos_err, ori_err, details = evaluator.compute(...)
# ============================================================================


@dataclass
class RolloutCostProfile:
    name: str
    tracking_mode: str = "pose"
    position_error_frame: str = "world"
    position_running_weight: float = 40.0
    position_terminal_weight: float = 180.0
    position_axis_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    orientation_running_weight: float = 18.0
    orientation_terminal_weight: float = 90.0
    joint_anchor_running_weight: float = 0.0
    joint_anchor_terminal_weight: float = 0.0
    action_weight: float = 0.08
    smooth_weight: float = 0.04
    box_weight_scale: float = 1.0
    box_hard_weight_scale: float = 6.0
    box_hard_clearance_ratio: float = 0.30
    self_collision_weight: float = 320.0
    static_collision_weight: float = 260.0
    self_extra_clearance: float = 0.020
    static_extra_clearance: float = 0.025
    self_hard_weight_scale: float = 6.0
    static_hard_weight_scale: float = 6.0
    self_hard_clearance_ratio: float = 0.30
    static_hard_clearance_ratio: float = 0.30
    singularity_weight: float = 0.0
    singularity_threshold: float = 0.18
    singularity_joint_indices: tuple[int, ...] = (3, 5)
    joint_limit_weight: float = 0.0
    joint_limit_margin_ratio: float = 0.12


class RolloutCostEvaluator:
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
        weighted_pos_delta = express_position_delta(
            pos_delta,
            target_rot6d,
            frame=self.profile.position_error_frame,
        )
        pos_weights = np.asarray(self.profile.position_axis_weights, dtype=np.float32).reshape(1, 1, 3)
        weighted_pos_sq = np.sum((weighted_pos_delta * pos_weights) ** 2, axis=-1)
        ori_error = orientation_error(tcp_rot6d, target_rot6d)
        position_tracking_cost = (
            self.profile.position_running_weight * np.sum(weighted_pos_sq[:, :-1], axis=1)
            + self.profile.position_terminal_weight * weighted_pos_sq[:, -1]
        )
        orientation_tracking_cost = (
            self.profile.orientation_running_weight * np.sum(ori_error[:, :-1] ** 2, axis=1)
            + self.profile.orientation_terminal_weight * ori_error[:, -1] ** 2
        )
        tracking_cost = position_tracking_cost + orientation_tracking_cost

        if target_q is not None and (
            float(self.profile.joint_anchor_running_weight) > 0.0
            or float(self.profile.joint_anchor_terminal_weight) > 0.0
        ):
            q_error = np.linalg.norm(q_rollouts - target_q[None, None, :], axis=-1)
            tracking_cost += self.profile.joint_anchor_running_weight * np.sum(q_error[:, :-1] ** 2, axis=1)
            tracking_cost += self.profile.joint_anchor_terminal_weight * q_error[:, -1] ** 2

        action_cost = np.sum(action_rollouts**2, axis=(1, 2))
        smooth_cost = np.sum(np.diff(action_rollouts, axis=1) ** 2, axis=(1, 2))
        action_smooth_cost = self.profile.action_weight * action_cost + self.profile.smooth_weight * smooth_cost

        singularity_cost = np.zeros(num_samples, dtype=np.float32)
        if float(self.profile.singularity_weight) > 0.0 and len(self.profile.singularity_joint_indices) > 0:
            joint_indices = np.asarray(self.profile.singularity_joint_indices, dtype=np.int64)
            joint_indices = joint_indices[(joint_indices >= 0) & (joint_indices < q_rollouts.shape[-1])]
            if joint_indices.size > 0:
                # sin(q) is a cheap proxy for elbow/wrist alignment singularities:
                # near 0 the corresponding revolute axes tend to lose leverage.
                leverage = np.abs(np.sin(q_rollouts[:, :, joint_indices]))
                shortfall = np.maximum(0.0, float(self.profile.singularity_threshold) - leverage)
                singularity_cost = float(self.profile.singularity_weight) * np.sum(shortfall**2, axis=(1, 2))

        joint_limit_cost = np.zeros(num_samples, dtype=np.float32)
        if float(self.profile.joint_limit_weight) > 0.0:
            q_mins = np.asarray(getattr(predictor, "q_mins", np.full((7,), -np.inf)), dtype=np.float32).reshape(1, 1, -1)
            q_maxs = np.asarray(getattr(predictor, "q_maxs", np.full((7,), np.inf)), dtype=np.float32).reshape(1, 1, -1)
            q_ranges = np.maximum(q_maxs - q_mins, 1e-6)
            lower_margin = (q_rollouts - q_mins) / q_ranges
            upper_margin = (q_maxs - q_rollouts) / q_ranges
            nearest_margin = np.minimum(lower_margin, upper_margin)
            margin_shortfall = np.maximum(0.0, float(self.profile.joint_limit_margin_ratio) - nearest_margin)
            joint_limit_cost = float(self.profile.joint_limit_weight) * np.sum(margin_shortfall**2, axis=(1, 2))

        collision_safety_cost = np.zeros(num_samples, dtype=np.float32)
        for box in table_obstacles:
            distances = point_aabb_distance(dense_points, box) - dense_radii
            hard_clearance = max(0.0, float(box.clearance) * float(self.profile.box_hard_clearance_ratio))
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

        if static_robot_points.size > 0:
            static_points = static_robot_points[None, None, :, :]
            static_radii = static_robot_radii[None, None, :]
            left_points = dense_points[:, :, :, None, :]
            distances = np.linalg.norm(left_points - static_points[:, :, None, :, :], axis=-1)
            soft_collision_distance = dense_radii[:, :, :, None] + static_radii[:, :, None, :] + float(self.profile.static_extra_clearance)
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

        total_cost = tracking_cost + action_smooth_cost + collision_safety_cost + singularity_cost + joint_limit_cost
        component_costs = {
            "position_tracking_cost": position_tracking_cost.astype(np.float32),
            "orientation_tracking_cost": orientation_tracking_cost.astype(np.float32),
            "tracking_cost": tracking_cost.astype(np.float32),
            "action_smooth_cost": action_smooth_cost.astype(np.float32),
            "collision_safety_cost": collision_safety_cost.astype(np.float32),
            "singularity_cost": singularity_cost.astype(np.float32),
            "joint_limit_cost": joint_limit_cost.astype(np.float32),
            "total_cost": total_cost.astype(np.float32),
        }
        return total_cost, pos_error[:, -1], ori_error[:, -1], component_costs


def build_pose_alignment_cost_evaluator(tuning: RolloutCostTuning | None = None):
    tuning = DEFAULT_ROLLOUT_COST_TUNING if tuning is None else tuning
    return RolloutCostEvaluator(
        RolloutCostProfile(
            name="pregrasp_pose_alignment",
            tracking_mode="pose",
            position_running_weight=tuning.pregrasp_position_running_weight,
            position_terminal_weight=tuning.pregrasp_position_terminal_weight,
            position_axis_weights=tuning.pregrasp_position_axis_weights,
            orientation_running_weight=tuning.pregrasp_orientation_running_weight,
            orientation_terminal_weight=tuning.pregrasp_orientation_terminal_weight,
            joint_anchor_running_weight=tuning.pregrasp_joint_anchor_running_weight,
            joint_anchor_terminal_weight=tuning.pregrasp_joint_anchor_terminal_weight,
            action_weight=tuning.pregrasp_action_weight,
            smooth_weight=tuning.pregrasp_smooth_weight,
            box_weight_scale=tuning.pregrasp_box_weight_scale,
            box_hard_weight_scale=tuning.pregrasp_box_hard_weight_scale,
            box_hard_clearance_ratio=tuning.pregrasp_box_hard_clearance_ratio,
            self_collision_weight=tuning.pregrasp_self_collision_weight,
            static_collision_weight=tuning.pregrasp_static_collision_weight,
            self_extra_clearance=tuning.pregrasp_self_extra_clearance_m,
            static_extra_clearance=tuning.pregrasp_static_extra_clearance_m,
            self_hard_weight_scale=tuning.pregrasp_self_hard_weight_scale,
            static_hard_weight_scale=tuning.pregrasp_static_hard_weight_scale,
            self_hard_clearance_ratio=tuning.pregrasp_self_hard_clearance_ratio,
            static_hard_clearance_ratio=tuning.pregrasp_static_hard_clearance_ratio,
            singularity_weight=tuning.pregrasp_singularity_weight,
            singularity_threshold=tuning.pregrasp_singularity_threshold,
            singularity_joint_indices=tuning.pregrasp_singularity_joint_indices,
            joint_limit_weight=tuning.pregrasp_joint_limit_weight,
            joint_limit_margin_ratio=tuning.pregrasp_joint_limit_margin_ratio,
        )
    )


def build_descent_position_cost_evaluator(tuning: RolloutCostTuning | None = None):
    tuning = DEFAULT_ROLLOUT_COST_TUNING if tuning is None else tuning
    return RolloutCostEvaluator(
        RolloutCostProfile(
            name="descent_pose_alignment",
            tracking_mode="pose",
            position_running_weight=tuning.descent_position_running_weight,
            position_terminal_weight=tuning.descent_position_terminal_weight,
            position_axis_weights=tuning.descent_position_axis_weights,
            orientation_running_weight=tuning.descent_orientation_running_weight,
            orientation_terminal_weight=tuning.descent_orientation_terminal_weight,
            joint_anchor_running_weight=tuning.descent_joint_anchor_running_weight,
            joint_anchor_terminal_weight=tuning.descent_joint_anchor_terminal_weight,
            action_weight=tuning.descent_action_weight,
            smooth_weight=tuning.descent_smooth_weight,
            box_weight_scale=tuning.descent_box_weight_scale,
            box_hard_weight_scale=tuning.descent_box_hard_weight_scale,
            box_hard_clearance_ratio=tuning.descent_box_hard_clearance_ratio,
            self_collision_weight=tuning.descent_self_collision_weight,
            static_collision_weight=tuning.descent_static_collision_weight,
            self_extra_clearance=tuning.descent_self_extra_clearance_m,
            static_extra_clearance=tuning.descent_static_extra_clearance_m,
            self_hard_weight_scale=tuning.descent_self_hard_weight_scale,
            static_hard_weight_scale=tuning.descent_static_hard_weight_scale,
            self_hard_clearance_ratio=tuning.descent_self_hard_clearance_ratio,
            static_hard_clearance_ratio=tuning.descent_static_hard_clearance_ratio,
            singularity_weight=tuning.descent_singularity_weight,
            singularity_threshold=tuning.descent_singularity_threshold,
            singularity_joint_indices=tuning.descent_singularity_joint_indices,
            joint_limit_weight=tuning.descent_joint_limit_weight,
            joint_limit_margin_ratio=tuning.descent_joint_limit_margin_ratio,
        )
    )

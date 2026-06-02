from __future__ import annotations

import numpy as np

from openarm_control.config import DEFAULT_COLLISION_TUNING
from openarm_control.collision.constants import SELF_COLLISION_PAIRS
from openarm_control.collision.geometry import append_root_to_link_points, build_dense_collision_points, point_aabb_distance
from openarm_control.math.pose import rot6d_to_matrix

# ============================================================================
# 关节空间碰撞检查模块
#
# 主要功能：
#   1. 使用 PINN 模型批量预测关节角对应的链节/TCP 位置；
#   2. 计算单个关节状态的碰撞惩罚；
#   3. 对两组关节角之间的插值路径进行碰撞安全检查。
#
# 主要输入：
#   predictor                  # Predictor，输入 q_batch 输出链节/TCP 位姿
#   q_batch                    # np.ndarray(N, 7)，待检测关节角
#   q_start/q_end              # np.ndarray(7,)，路径起点/终点关节角
#   table_obstacles            # list[BoxObstacle]，桌面/平台障碍物
#   static_robot_points/radii  # np.ndarray，静态障碍物点和半径
#
# 主要输出：
#   penalties   # np.ndarray(N,)，每个关节状态的碰撞惩罚
#   metrics     # dict，路径最大/平均/终点碰撞惩罚和是否安全
#   is_valid    # bool，状态或路径是否低于安全阈值
#
# 调用示例：
#   penalty = checker.collision_penalty(q_batch)
#   metrics = checker.segment_collision_metrics(q_start, q_end)
# ============================================================================


class JointSpaceCollisionChecker:
    def __init__(
        self,
        predictor,
        table_obstacles,
        static_robot_points,
        static_robot_radii,
        left_root_pos,
        left_chain_radii,
        tcp_attached_offsets_local,
        tcp_attached_radii,
        q_mins,
        q_maxs,
        self_extra_clearance=None,
        static_extra_clearance=None,
        self_collision_weight=None,
        static_collision_weight=None,
        validity_tolerance=None,
        numeric_tolerance=None,
        out_of_bounds_penalty=None,
    ):
        tuning = DEFAULT_COLLISION_TUNING
        self.predictor = predictor
        self.table_obstacles = list(table_obstacles)
        self.static_robot_points = np.asarray(static_robot_points, dtype=np.float32)
        self.static_robot_radii = np.asarray(static_robot_radii, dtype=np.float32)
        self.left_root_pos = np.asarray(left_root_pos, dtype=np.float32)
        self.left_chain_radii = np.asarray(left_chain_radii, dtype=np.float32)
        self.tcp_attached_offsets_local = np.asarray(tcp_attached_offsets_local, dtype=np.float32)
        self.tcp_attached_radii = np.asarray(tcp_attached_radii, dtype=np.float32)
        self.q_mins = np.asarray(q_mins, dtype=np.float32)
        self.q_maxs = np.asarray(q_maxs, dtype=np.float32)
        self.self_extra_clearance = float(tuning.self_extra_clearance_m if self_extra_clearance is None else self_extra_clearance)
        self.static_extra_clearance = float(tuning.static_extra_clearance_m if static_extra_clearance is None else static_extra_clearance)
        self.self_collision_weight = float(tuning.self_collision_weight if self_collision_weight is None else self_collision_weight)
        self.static_collision_weight = float(tuning.static_collision_weight if static_collision_weight is None else static_collision_weight)
        self.validity_tolerance = float(tuning.collision_validity_tolerance if validity_tolerance is None else validity_tolerance)
        self.numeric_tolerance = float(tuning.guided_path_numeric_tolerance if numeric_tolerance is None else numeric_tolerance)
        self.out_of_bounds_penalty = float(tuning.out_of_bounds_penalty if out_of_bounds_penalty is None else out_of_bounds_penalty)
        self.link_radii = self.left_chain_radii[1:]

    def collision_details(self, q_batch):
        """Return soft penalty plus geometric clearance diagnostics for each state.

        `penalty` is a soft risk cost: it becomes positive inside configured
        clearance buffers. `min_hard_margin_m` is the true geometric margin
        before extra clearances are applied; negative means actual overlap.
        """
        q_batch = np.asarray(q_batch, dtype=np.float32)
        if q_batch.ndim == 1:
            q_batch = q_batch[None, :]

        out_of_bounds = np.logical_or(q_batch < self.q_mins[None, :], q_batch > self.q_maxs[None, :])
        penalties = self.out_of_bounds_penalty * np.sum(out_of_bounds.astype(np.float32), axis=1)
        min_hard_margin = np.full(q_batch.shape[0], np.inf, dtype=np.float32)
        min_soft_margin = np.full(q_batch.shape[0], np.inf, dtype=np.float32)

        pose_batch = self.predictor.predict(np.clip(q_batch, self.q_mins, self.q_maxs))
        tcp_pos, tcp_rot6d = self.predictor.extract_tcp_pose(pose_batch)
        sparse_link_points = self.predictor.extract_link_points(pose_batch)
        chain_points = append_root_to_link_points(sparse_link_points, self.left_root_pos)
        dense_points, dense_radii = build_dense_collision_points(chain_points, self.left_chain_radii)

        if self.tcp_attached_offsets_local.size > 0:
            tcp_rot = rot6d_to_matrix(tcp_rot6d)
            attached_offsets = np.einsum("nij,kj->nki", tcp_rot, self.tcp_attached_offsets_local)
            attached_points = tcp_pos[:, None, :] + attached_offsets
            dense_points = np.concatenate([dense_points, attached_points], axis=1)
            dense_radii = np.concatenate([dense_radii, self.tcp_attached_radii.astype(np.float32)], axis=0)

        dense_radii_expanded = dense_radii[None, :]

        for box in self.table_obstacles:
            distances = point_aabb_distance(dense_points, box) - dense_radii_expanded
            min_hard_margin = np.minimum(min_hard_margin, np.min(distances, axis=1))
            min_soft_margin = np.minimum(min_soft_margin, np.min(distances - float(box.clearance), axis=1))
            penetration = np.maximum(0.0, float(box.clearance) - distances)
            penalties += float(box.weight) * np.sum(penetration**2, axis=1)

        for i, j in SELF_COLLISION_PAIRS:
            distances = np.linalg.norm(sparse_link_points[:, i] - sparse_link_points[:, j], axis=-1)
            hard_distance = self.link_radii[i] + self.link_radii[j]
            collision_distance = hard_distance + self.self_extra_clearance
            min_hard_margin = np.minimum(min_hard_margin, distances - hard_distance)
            min_soft_margin = np.minimum(min_soft_margin, distances - collision_distance)
            penetration = np.maximum(0.0, collision_distance - distances)
            penalties += self.self_collision_weight * (penetration**2)

        if self.static_robot_points.size > 0:
            distances = np.linalg.norm(
                dense_points[:, :, None, :] - self.static_robot_points[None, None, :, :],
                axis=-1,
            )
            hard_distance = dense_radii_expanded[:, :, None] + self.static_robot_radii[None, None, :]
            collision_distance = hard_distance + self.static_extra_clearance
            min_hard_margin = np.minimum(min_hard_margin, np.min(distances - hard_distance, axis=(1, 2)))
            min_soft_margin = np.minimum(min_soft_margin, np.min(distances - collision_distance, axis=(1, 2)))
            penetration = np.maximum(0.0, collision_distance - distances)
            penalties += self.static_collision_weight * np.sum(penetration**2, axis=(1, 2))

        has_any_collision_geometry = np.isfinite(min_hard_margin)
        min_hard_margin = np.where(has_any_collision_geometry, min_hard_margin, np.inf).astype(np.float32)
        min_soft_margin = np.where(np.isfinite(min_soft_margin), min_soft_margin, np.inf).astype(np.float32)
        hard_collision = np.logical_or(min_hard_margin < 0.0, np.any(out_of_bounds, axis=1))
        return {
            "penalty": penalties.astype(np.float32),
            "min_hard_margin_m": min_hard_margin,
            "min_soft_margin_m": min_soft_margin,
            "hard_collision": hard_collision.astype(bool),
            "out_of_bounds": np.any(out_of_bounds, axis=1).astype(bool),
        }

    def collision_penalty(self, q_batch):
        return self.collision_details(q_batch)["penalty"]

    def is_state_valid(self, q, penalty_eps=None):
        threshold = self.validity_tolerance if penalty_eps is None else float(penalty_eps)
        return bool(self.collision_penalty(np.asarray(q, dtype=np.float32))[0] <= threshold)

    def segment_collision_penalties(self, q_start, q_end, edge_step=None, clip_to_bounds=False):
        edge_step = DEFAULT_COLLISION_TUNING.guided_path_edge_step_rad if edge_step is None else edge_step
        q_start = np.asarray(q_start, dtype=np.float32).reshape(7)
        q_end = np.asarray(q_end, dtype=np.float32).reshape(7)
        if clip_to_bounds:
            q_start = np.clip(q_start, self.q_mins, self.q_maxs)
            q_end = np.clip(q_end, self.q_mins, self.q_maxs)
        max_delta = float(np.max(np.abs(q_end - q_start)))
        steps = max(1, int(np.ceil(max_delta / max(float(edge_step), 1e-6))))
        alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
        q_samples = q_start[None, :] * (1.0 - alphas[:, None]) + q_end[None, :] * alphas[:, None]
        return self.collision_penalty(q_samples)

    def segment_collision_metrics(
        self,
        q_start,
        q_end,
        edge_step=None,
        penalty_limit=None,
        clip_to_bounds=False,
    ):
        edge_step = DEFAULT_COLLISION_TUNING.guided_path_edge_step_rad if edge_step is None else edge_step
        penalties = self.segment_collision_penalties(
            q_start,
            q_end,
            edge_step=edge_step,
            clip_to_bounds=clip_to_bounds,
        )
        q_start = np.asarray(q_start, dtype=np.float32).reshape(7)
        q_end = np.asarray(q_end, dtype=np.float32).reshape(7)
        if clip_to_bounds:
            q_start = np.clip(q_start, self.q_mins, self.q_maxs)
            q_end = np.clip(q_end, self.q_mins, self.q_maxs)
        max_delta = float(np.max(np.abs(q_end - q_start)))
        steps = max(1, int(np.ceil(max_delta / max(float(edge_step), 1e-6))))
        alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
        q_samples = q_start[None, :] * (1.0 - alphas[:, None]) + q_end[None, :] * alphas[:, None]
        details = self.collision_details(q_samples)
        limit = self.validity_tolerance if penalty_limit is None else float(penalty_limit)
        return {
            "max_penalty": float(np.max(penalties)),
            "mean_penalty": float(np.mean(penalties)),
            "end_penalty": float(penalties[-1]),
            "penalty_limit": float(limit),
            "is_path_safe": bool(np.all(penalties <= limit + self.numeric_tolerance)),
            "min_hard_margin_m": float(np.min(details["min_hard_margin_m"])),
            "min_soft_margin_m": float(np.min(details["min_soft_margin_m"])),
            "has_hard_collision": bool(np.any(details["hard_collision"])),
            "num_checks": int(penalties.shape[0]),
        }

    def is_segment_valid(self, q_start, q_end, edge_step=None, penalty_eps=None, clip_to_bounds=False):
        return bool(
            self.segment_collision_metrics(
                q_start,
                q_end,
                edge_step=edge_step,
                penalty_limit=penalty_eps,
                clip_to_bounds=clip_to_bounds,
            )["is_path_safe"]
        )

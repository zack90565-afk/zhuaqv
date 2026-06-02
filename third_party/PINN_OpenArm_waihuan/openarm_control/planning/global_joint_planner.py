"""关节空间全局规划模块。

输入:
- 目标末端位姿、关节上下限、碰撞检查器和 RRT-Connect 参数。
- 当前关节状态与候选路径。

输出:
- 可用于外环跟踪的无碰撞关节路径。
- 目标位姿对应的关节解和路径后处理结果。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..controllers.mppi_pose_controller import (
    SELF_COLLISION_PAIRS,
    STATIC_COLLISION_WEIGHT,
    SELF_COLLISION_WEIGHT,
    append_root_to_link_points,
    build_dense_collision_points,
    orientation_error,
    point_aabb_distance,
    rot6d_to_matrix,
    transform_to_pos_rot6d,
)


@dataclass
class RRTConnectConfig:
    max_iterations: int = 2200
    step_size: float = 0.24
    goal_bias: float = 0.20
    edge_step: float = 0.08
    connect_threshold: float = 0.12
    shortcut_passes: int = 160
    waypoint_spacing: float = 0.16


@dataclass
class _TreeNode:
    q: np.ndarray
    parent: int


class JointSpaceCollisionChecker:
    """关节空间碰撞检查器。

    输入:
    - MuJoCo 预测结果、障碍物信息和待检测的关节配置。

    输出:
    - 单点或路径段的碰撞判定结果。
    """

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
        self_extra_clearance=0.020,
        static_extra_clearance=0.025,
        self_collision_weight=SELF_COLLISION_WEIGHT,
        static_collision_weight=STATIC_COLLISION_WEIGHT,
        validity_tolerance=0.5,
    ):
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
        self.self_extra_clearance = float(self_extra_clearance)
        self.static_extra_clearance = float(static_extra_clearance)
        self.self_collision_weight = float(self_collision_weight)
        self.static_collision_weight = float(static_collision_weight)
        self.validity_tolerance = float(validity_tolerance)
        self.link_radii = self.left_chain_radii[1:]

    def with_obstacles(self, table_obstacles):
        return JointSpaceCollisionChecker(
            predictor=self.predictor,
            table_obstacles=table_obstacles,
            static_robot_points=self.static_robot_points,
            static_robot_radii=self.static_robot_radii,
            left_root_pos=self.left_root_pos,
            left_chain_radii=self.left_chain_radii,
            tcp_attached_offsets_local=self.tcp_attached_offsets_local,
            tcp_attached_radii=self.tcp_attached_radii,
            q_mins=self.q_mins,
            q_maxs=self.q_maxs,
            self_extra_clearance=self.self_extra_clearance,
            static_extra_clearance=self.static_extra_clearance,
            self_collision_weight=self.self_collision_weight,
            static_collision_weight=self.static_collision_weight,
            validity_tolerance=self.validity_tolerance,
        )

    def collision_penalty(self, q_batch):
        q_batch = np.asarray(q_batch, dtype=np.float32)
        if q_batch.ndim == 1:
            q_batch = q_batch[None, :]

        out_of_bounds = np.logical_or(q_batch < self.q_mins[None, :], q_batch > self.q_maxs[None, :])
        penalties = 1e6 * np.sum(out_of_bounds.astype(np.float32), axis=1)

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
            penetration = np.maximum(0.0, float(box.clearance) - distances)
            penalties += float(box.weight) * np.sum(penetration ** 2, axis=1)

        for i, j in SELF_COLLISION_PAIRS:
            distances = np.linalg.norm(sparse_link_points[:, i] - sparse_link_points[:, j], axis=-1)
            collision_distance = self.link_radii[i] + self.link_radii[j] + self.self_extra_clearance
            penetration = np.maximum(0.0, collision_distance - distances)
            penalties += self.self_collision_weight * (penetration ** 2)

        if self.static_robot_points.size > 0:
            distances = np.linalg.norm(
                dense_points[:, :, None, :] - self.static_robot_points[None, None, :, :],
                axis=-1,
            )
            collision_distance = (
                dense_radii_expanded[:, :, None]
                + self.static_robot_radii[None, None, :]
                + self.static_extra_clearance
            )
            penetration = np.maximum(0.0, collision_distance - distances)
            penalties += self.static_collision_weight * np.sum(penetration ** 2, axis=(1, 2))

        return penalties.astype(np.float32)

    def is_state_valid(self, q, penalty_eps=None):
        if penalty_eps is None:
            penalty_eps = self.validity_tolerance
        return bool(self.collision_penalty(np.asarray(q, dtype=np.float32))[0] <= penalty_eps)

    def is_segment_valid(self, q_start, q_end, edge_step, penalty_eps=None):
        if penalty_eps is None:
            penalty_eps = self.validity_tolerance
        q_start = np.asarray(q_start, dtype=np.float32)
        q_end = np.asarray(q_end, dtype=np.float32)
        max_delta = float(np.max(np.abs(q_end - q_start)))
        steps = max(1, int(np.ceil(max_delta / max(edge_step, 1e-6))))
        alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
        q_samples = q_start[None, :] * (1.0 - alphas[:, None]) + q_end[None, :] * alphas[:, None]
        penalties = self.collision_penalty(q_samples)
        return bool(np.all(penalties <= penalty_eps))


def solve_pose_goal_joint(
    predictor,
    target_transform,
    q_mins,
    q_maxs,
    init_q=None,
    collision_checker=None,
    num_samples=768,
    num_iterations=9,
    elite_frac=0.08,
    position_weight=260.0,
    orientation_weight=70.0,
    init_regularization=0.08,
    center_regularization=0.015,
    collision_weight=1.0,
):
    """为目标位姿搜索一个可行关节解。

    输入:
    - 目标位姿、关节上下限、初值和碰撞检查器。

    输出:
    - 满足位姿与碰撞约束的关节解及调试信息。
    """

    target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
    q_mins = np.asarray(q_mins, dtype=np.float32)
    q_maxs = np.asarray(q_maxs, dtype=np.float32)
    q_center = 0.5 * (q_mins + q_maxs)
    if init_q is None:
        init_q = q_center.copy()
    else:
        init_q = np.asarray(init_q, dtype=np.float32)

    mu = init_q.copy()
    sigma = np.maximum(0.30 * (q_maxs - q_mins), 0.35).astype(np.float32)
    min_sigma = np.full(7, 0.05, dtype=np.float32)
    elite_count = max(12, int(num_samples * elite_frac))

    best_q = init_q.copy()
    best_cost = np.inf
    best_valid_q = None
    best_valid_cost = np.inf

    for _ in range(int(num_iterations)):
        gaussian_count = max(1, int(0.75 * num_samples))
        uniform_count = max(0, int(num_samples) - gaussian_count)

        gaussian_samples = mu[None, :] + np.random.randn(gaussian_count, 7).astype(np.float32) * sigma[None, :]
        uniform_samples = np.random.uniform(q_mins, q_maxs, size=(uniform_count, 7)).astype(np.float32)
        samples = np.concatenate([gaussian_samples, uniform_samples], axis=0)
        samples = np.clip(samples, q_mins, q_maxs)
        samples[0] = best_q
        if samples.shape[0] > 1:
            samples[1] = init_q
        if best_valid_q is not None and samples.shape[0] > 2:
            samples[2] = best_valid_q

        pose_batch = predictor.predict(samples)
        tcp_pos, tcp_rot6d = predictor.extract_tcp_pose(pose_batch)
        pos_err = np.linalg.norm(tcp_pos - target_pos[None, :], axis=1)
        ori_err = orientation_error(tcp_rot6d, target_rot6d)
        cost = (
            position_weight * (pos_err ** 2)
            + orientation_weight * (ori_err ** 2)
            + init_regularization * np.sum((samples - init_q[None, :]) ** 2, axis=1)
            + center_regularization * np.sum((samples - q_center[None, :]) ** 2, axis=1)
        )

        if collision_checker is not None:
            collision_cost = collision_checker.collision_penalty(samples)
            cost = cost + collision_weight * collision_cost
            valid_mask = collision_cost <= collision_checker.validity_tolerance
        else:
            valid_mask = np.ones(samples.shape[0], dtype=bool)

        best_idx = int(np.argmin(cost))
        if float(cost[best_idx]) < best_cost:
            best_cost = float(cost[best_idx])
            best_q = samples[best_idx].copy()

        if np.any(valid_mask):
            valid_indices = np.where(valid_mask)[0]
            valid_best_local = int(valid_indices[np.argmin(cost[valid_mask])])
            if float(cost[valid_best_local]) < best_valid_cost:
                best_valid_cost = float(cost[valid_best_local])
                best_valid_q = samples[valid_best_local].copy()

        elite_idx = np.argsort(cost)[:elite_count]
        elite = samples[elite_idx]
        elite_mean = np.mean(elite, axis=0)
        elite_std = np.std(elite, axis=0)
        mu = 0.75 * elite_mean + 0.25 * best_q
        sigma = np.maximum(0.90 * elite_std + 0.10 * sigma, min_sigma)

    q_solution = best_valid_q if best_valid_q is not None else best_q
    pose_batch = predictor.predict(q_solution[None, :])
    tcp_pos, tcp_rot6d = predictor.extract_tcp_pose(pose_batch)
    pos_err = float(np.linalg.norm(tcp_pos[0] - target_pos))
    ori_err = float(orientation_error(tcp_rot6d, target_rot6d)[0])
    return q_solution.astype(np.float32), {
        "best_pos_err": pos_err,
        "best_ori_err_deg": float(np.degrees(ori_err)),
        "collision_free": bool(collision_checker.is_state_valid(q_solution)) if collision_checker is not None else True,
    }


class RRTConnectPlanner:
    """RRT-Connect 关节路径规划器。

    输入:
    - 起点关节、终点关节、碰撞检查器和规划参数。

    输出:
    - 从起点到终点的离散无碰撞关节路径。
    """

    def __init__(self, collision_checker: JointSpaceCollisionChecker, q_mins, q_maxs, config=None):
        self.collision_checker = collision_checker
        self.q_mins = np.asarray(q_mins, dtype=np.float32)
        self.q_maxs = np.asarray(q_maxs, dtype=np.float32)
        self.config = config if config is not None else RRTConnectConfig()

    def plan(self, q_start, q_goal):
        q_start = np.asarray(q_start, dtype=np.float32)
        q_goal = np.asarray(q_goal, dtype=np.float32)
        if not self.collision_checker.is_state_valid(q_start):
            raise ValueError("RRT start configuration is in collision.")
        if not self.collision_checker.is_state_valid(q_goal):
            raise ValueError("RRT goal configuration is in collision.")

        if self.collision_checker.is_segment_valid(q_start, q_goal, self.config.edge_step):
            direct_path = np.stack([q_start, q_goal], axis=0)
            return densify_joint_path(
                shortcut_joint_path(direct_path, self.collision_checker, self.config),
                spacing=self.config.waypoint_spacing,
            )

        start_tree = [_TreeNode(q=q_start.copy(), parent=-1)]
        goal_tree = [_TreeNode(q=q_goal.copy(), parent=-1)]

        for iteration in range(int(self.config.max_iterations)):
            active_tree, other_tree = (start_tree, goal_tree) if iteration % 2 == 0 else (goal_tree, start_tree)
            q_sample = self._sample_configuration(q_goal if active_tree is start_tree else q_start)
            extend_status, new_active_idx = self._extend(active_tree, q_sample)
            if extend_status == "trapped":
                continue

            q_new = active_tree[new_active_idx].q
            connect_status, new_other_idx = self._connect(other_tree, q_new)
            if connect_status == "reached":
                if active_tree is start_tree:
                    path = self._merge_trees(start_tree, new_active_idx, goal_tree, new_other_idx)
                else:
                    path = self._merge_trees(start_tree, new_other_idx, goal_tree, new_active_idx)
                path = shortcut_joint_path(path, self.collision_checker, self.config)
                return densify_joint_path(path, spacing=self.config.waypoint_spacing)

        raise RuntimeError("RRT-Connect failed to find a collision-free path within the iteration budget.")

    def _sample_configuration(self, bias_target):
        if np.random.rand() < self.config.goal_bias:
            return np.asarray(bias_target, dtype=np.float32).copy()
        return np.random.uniform(self.q_mins, self.q_maxs).astype(np.float32)

    def _nearest_index(self, tree, q_query):
        node_array = np.stack([node.q for node in tree], axis=0)
        distances = np.linalg.norm(node_array - q_query[None, :], axis=1)
        return int(np.argmin(distances))

    def _steer(self, q_from, q_to):
        delta = np.asarray(q_to, dtype=np.float32) - np.asarray(q_from, dtype=np.float32)
        distance = float(np.linalg.norm(delta))
        if distance <= self.config.step_size:
            return np.asarray(q_to, dtype=np.float32).copy(), True
        q_new = np.asarray(q_from, dtype=np.float32) + (self.config.step_size / max(distance, 1e-6)) * delta
        return np.clip(q_new, self.q_mins, self.q_maxs), False

    def _extend(self, tree, q_target):
        nearest_idx = self._nearest_index(tree, q_target)
        q_near = tree[nearest_idx].q
        q_new, reached = self._steer(q_near, q_target)
        if not self.collision_checker.is_segment_valid(q_near, q_new, self.config.edge_step):
            return "trapped", nearest_idx
        tree.append(_TreeNode(q=q_new.copy(), parent=nearest_idx))
        return ("reached" if reached else "advanced"), len(tree) - 1

    def _connect(self, tree, q_target):
        last_idx = -1
        while True:
            status, last_idx = self._extend(tree, q_target)
            if status != "advanced":
                return status, last_idx

    def _path_from_root(self, tree, node_idx):
        path = []
        while node_idx >= 0:
            path.append(tree[node_idx].q.copy())
            node_idx = tree[node_idx].parent
        path.reverse()
        return path

    def _merge_trees(self, start_tree, start_node_idx, goal_tree, goal_node_idx):
        start_path = self._path_from_root(start_tree, start_node_idx)
        goal_path = self._path_from_root(goal_tree, goal_node_idx)
        return np.asarray(start_path + goal_path[-2::-1], dtype=np.float32)


def shortcut_joint_path(path, collision_checker, config: RRTConnectConfig):
    """对离散关节路径执行捷径平滑。

    输入:
    - 原始路径、碰撞检查器和规划配置。

    输出:
    - 更短、更平滑的关节路径。
    """

    path = np.asarray(path, dtype=np.float32)
    if path.shape[0] <= 2:
        return path

    shortened = [point.copy() for point in path]
    for _ in range(int(config.shortcut_passes)):
        if len(shortened) <= 2:
            break
        i = int(np.random.randint(0, len(shortened) - 1))
        j = int(np.random.randint(i + 1, len(shortened)))
        if j <= i + 1:
            continue
        if collision_checker.is_segment_valid(shortened[i], shortened[j], config.edge_step):
            shortened = shortened[: i + 1] + shortened[j:]
    return np.asarray(shortened, dtype=np.float32)


def densify_joint_path(path, spacing):
    """按给定间隔对关节路径补点。

    输入:
    - 原始路径和段间距。

    输出:
    - 适合轨迹跟踪的高密度关节路径。
    """

    path = np.asarray(path, dtype=np.float32)
    if path.shape[0] <= 1:
        return path

    spacing = float(max(spacing, 1e-4))
    dense = [path[0].copy()]
    for idx in range(path.shape[0] - 1):
        q_start = path[idx]
        q_end = path[idx + 1]
        distance = float(np.linalg.norm(q_end - q_start))
        steps = max(1, int(np.ceil(distance / spacing)))
        for step in range(1, steps + 1):
            alpha = step / steps
            q_interp = (1.0 - alpha) * q_start + alpha * q_end
            dense.append(q_interp.astype(np.float32))
    return np.asarray(dense, dtype=np.float32)

from __future__ import annotations

import numpy as np

from openarm_control.config import DEFAULT_ROLLOUT_COST_TUNING
from openarm_control.costs.rollout_cost import build_pose_alignment_cost_evaluator
from openarm_control.math.pose import transform_to_pos_rot6d

# ============================================================================
# MPPI 优化器模块
#
# 主要功能：
#   1. 在当前关节角附近采样多条关节动作序列；
#   2. 调用 PINN 模型预测 rollout 位姿；
#   3. 调用 rollout 代价函数评估采样序列；
#   4. 使用 softmax 权重更新 nominal action sequence，输出下一步关节目标。
#
# 主要输入：
#   q_current      # np.ndarray(7,)，当前左臂关节角
#   predictor      # Predictor，批量预测关节角对应的链节/TCP 位姿
#   cost_evaluator # RolloutCostEvaluator，rollout 评分器
#   target_pos     # np.ndarray(3,)，目标 TCP 位置
#   target_rot6d   # np.ndarray(6,)，目标 TCP 姿态 6D 表示
#
# 主要输出：
#   q_next         # np.ndarray(7,)，下一控制周期关节目标
#   debug          # dict，总代价、分项代价、采样规模、优化迭代历史等调试信息
#
# 调用示例：
#   controller = MPPIController(...)
#   q_next, debug = controller.command(q_current)
# ============================================================================


def softmax_weights(costs, temperature):
    shifted = costs - np.min(costs)
    weights = np.exp(-shifted / max(temperature, 1e-6))
    return weights / np.sum(weights)


class MPPIController:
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
        self.q_mins = np.asarray(q_mins, dtype=np.float32)
        self.q_maxs = np.asarray(q_maxs, dtype=np.float32)
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.num_iterations = int(num_iterations)
        self.temperature = float(temperature)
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
        self.u_nominal = np.zeros((self.horizon, 7), dtype=np.float32)
        self.cost_evaluator = (
            cost_evaluator
            if cost_evaluator is not None
            else build_pose_alignment_cost_evaluator(DEFAULT_ROLLOUT_COST_TUNING)
        )
        self.set_target_pose(target_pos, target_rot6d)

    def set_target_pose(self, target_pos, target_rot6d):
        self.target_pos = np.asarray(target_pos, dtype=np.float32)
        self.target_rot6d = np.asarray(target_rot6d, dtype=np.float32)

    def set_target_transform(self, target_transform):
        target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
        self.set_target_pose(target_pos, target_rot6d)

    def reset_nominal(self):
        self.u_nominal[:] = 0.0

    def set_cost_evaluator(self, cost_evaluator):
        self.cost_evaluator = cost_evaluator

    def set_sampling_params(
        self,
        delta_q_limit=None,
        noise_sigma=None,
        temperature=None,
        num_samples=None,
        num_iterations=None,
    ):
        if delta_q_limit is not None:
            self.delta_q_limit = np.asarray(delta_q_limit, dtype=np.float32)
        if noise_sigma is not None:
            self.noise_sigma = np.asarray(noise_sigma, dtype=np.float32)
        if temperature is not None:
            self.temperature = float(temperature)
        if num_samples is not None:
            self.num_samples = int(num_samples)
        if num_iterations is not None:
            self.num_iterations = int(num_iterations)

    def set_collision_environment(
        self,
        *,
        static_robot_points=None,
        static_robot_radii=None,
        table_obstacles=None,
        tcp_attached_offsets_local=None,
        tcp_attached_radii=None,
    ):
        """切换 MPPI rollout 使用的碰撞环境。

        输入：
            static_robot_points/static_robot_radii：静态障碍物点云和半径；
            table_obstacles：桌面/平台等盒体障碍；
            tcp_attached_offsets_local/tcp_attached_radii：随 TCP 运动的夹爪碰撞近似。

        输出：
            无返回值，直接更新后续 MPPI rollout 的碰撞代价输入。
        """
        if table_obstacles is not None:
            self.table_obstacles = list(table_obstacles)
        if static_robot_points is not None:
            self.static_robot_points = np.asarray(static_robot_points, dtype=np.float32)
        if static_robot_radii is not None:
            self.static_robot_radii = np.asarray(static_robot_radii, dtype=np.float32)
        if tcp_attached_offsets_local is not None:
            self.tcp_attached_offsets_local = np.asarray(tcp_attached_offsets_local, dtype=np.float32)
        if tcp_attached_radii is not None:
            self.tcp_attached_radii = np.asarray(tcp_attached_radii, dtype=np.float32)

    def set_target_joint(self, target_q):
        self.target_q = None if target_q is None else np.asarray(target_q, dtype=np.float32).copy()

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
            "position_tracking_cost": float(component_costs["position_tracking_cost"][0]),
            "orientation_tracking_cost": float(component_costs["orientation_tracking_cost"][0]),
            "tracking_cost": float(component_costs["tracking_cost"][0]),
            "action_smooth_cost": float(component_costs["action_smooth_cost"][0]),
            "collision_safety_cost": float(component_costs["collision_safety_cost"][0]),
            "singularity_cost": float(component_costs.get("singularity_cost", np.asarray([0.0], dtype=np.float32))[0]),
            "joint_limit_cost": float(component_costs.get("joint_limit_cost", np.asarray([0.0], dtype=np.float32))[0]),
            "total_cost": float(component_costs["total_cost"][0]),
        }

    def command(
        self,
        q_current,
        delta_q_limit=None,
        noise_sigma=None,
        temperature=None,
        num_samples=None,
        num_iterations=None,
    ):
        q_current = np.asarray(q_current, dtype=np.float32)
        delta_q_limit = self.delta_q_limit if delta_q_limit is None else np.asarray(delta_q_limit, dtype=np.float32)
        noise_sigma = self.noise_sigma if noise_sigma is None else np.asarray(noise_sigma, dtype=np.float32)
        temperature = self.temperature if temperature is None else float(temperature)
        num_samples = self.num_samples if num_samples is None else int(num_samples)
        num_iterations = self.num_iterations if num_iterations is None else int(num_iterations)
        iteration_history = []
        costs = np.zeros((num_samples,), dtype=np.float32)
        for iteration_idx in range(num_iterations):
            noise = np.random.normal(
                loc=0.0,
                scale=noise_sigma[None, None, :],
                size=(num_samples, self.horizon, 7),
            ).astype(np.float32)
            action_rollouts = np.clip(
                self.u_nominal[None, :, :] + noise,
                -delta_q_limit[None, None, :],
                delta_q_limit[None, None, :],
            )
            q_rollouts = np.zeros_like(action_rollouts)
            q_prev = np.repeat(q_current[None, :], num_samples, axis=0)
            for t in range(self.horizon):
                q_prev = np.clip(q_prev + action_rollouts[:, t, :], self.q_mins, self.q_maxs)
                q_rollouts[:, t, :] = q_prev

            pose_rollouts = self.predictor.predict(q_rollouts.reshape(-1, 7)).reshape(num_samples, self.horizon, -1)
            costs, _, _, _ = self.cost_evaluator.compute(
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
            weights = softmax_weights(costs, temperature)
            self.u_nominal += np.sum(weights[:, None, None] * noise, axis=0)
            self.u_nominal = np.clip(self.u_nominal, -delta_q_limit[None, :], delta_q_limit[None, :])
            weighted_debug = self._evaluate_action_sequence(q_current, self.u_nominal)
            iteration_history.append(
                {
                    "iteration": int(iteration_idx),
                    "position_tracking_cost": weighted_debug["position_tracking_cost"],
                    "orientation_tracking_cost": weighted_debug["orientation_tracking_cost"],
                    "tracking_cost": weighted_debug["tracking_cost"],
                    "action_smooth_cost": weighted_debug["action_smooth_cost"],
                    "collision_safety_cost": weighted_debug["collision_safety_cost"],
                    "singularity_cost": weighted_debug["singularity_cost"],
                    "joint_limit_cost": weighted_debug["joint_limit_cost"],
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
            "position_tracking_cost": float(weighted_debug["position_tracking_cost"]),
            "orientation_tracking_cost": float(weighted_debug["orientation_tracking_cost"]),
            "tracking_cost": float(weighted_debug["tracking_cost"]),
            "action_smooth_cost": float(weighted_debug["action_smooth_cost"]),
            "collision_safety_cost": float(weighted_debug["collision_safety_cost"]),
            "singularity_cost": float(weighted_debug["singularity_cost"]),
            "joint_limit_cost": float(weighted_debug["joint_limit_cost"]),
            "total_cost": float(weighted_debug["total_cost"]),
            "cost_history": iteration_history,
            "num_samples": int(num_samples),
            "num_iterations": int(num_iterations),
        }
        self.u_nominal[:-1] = self.u_nominal[1:]
        self.u_nominal[-1] = 0.0
        return q_next, debug

from __future__ import annotations

import numpy as np

from openarm_control.math.pose import (
    express_position_delta,
    express_position_jacobian,
    orientation_error_vector,
    transform_to_pos_rot6d,
)

# ============================================================================
# PINN 局部 IK 求解模块
#
# 主要功能：
#   1. 基于 PINN 预测的 TCP 位姿和雅可比，做阻尼最小二乘局部 IK；
#   2. 使用有限差分计算姿态误差对关节角的雅可比；
#   3. 可选叠加碰撞惩罚和名义关节角 nullspace 约束。
#
# 主要输入：
#   predictor        # Predictor，提供 predict 和 compute_tcp_pose_jacobian
#   target_transform # np.ndarray(4, 4)，目标 TCP 位姿
#   q_init           # np.ndarray(7,)，IK 初始关节角
#   q_mins/q_maxs    # np.ndarray(7,)，关节上下限
#   collision_checker# 可选 JointSpaceCollisionChecker
#
# 主要输出：
#   q_solution       # np.ndarray(7,)，局部 IK 求解出的候选关节角
#   jacobian         # np.ndarray(3, 7)，姿态误差有限差分雅可比
#
# 调用示例：
#   q_refined = solve_local_pose_goal_joint(predictor, target_transform, q_init, q_mins, q_maxs)
# ============================================================================


def compute_orientation_jacobian_fd(
    predictor,
    q_now,
    target_rot6d,
    q_mins,
    q_maxs,
    finite_difference_eps=1e-4,
):
    q_now = np.asarray(q_now, dtype=np.float32).reshape(7)
    q_mins = np.asarray(q_mins, dtype=np.float32)
    q_maxs = np.asarray(q_maxs, dtype=np.float32)

    samples = []
    deltas = []
    for joint_idx in range(7):
        q_plus = q_now.copy()
        q_minus = q_now.copy()
        q_plus[joint_idx] = np.clip(q_plus[joint_idx] + float(finite_difference_eps), q_mins[joint_idx], q_maxs[joint_idx])
        q_minus[joint_idx] = np.clip(q_minus[joint_idx] - float(finite_difference_eps), q_mins[joint_idx], q_maxs[joint_idx])
        samples.extend([q_plus, q_minus])
        deltas.append(max(float(q_plus[joint_idx] - q_minus[joint_idx]), 1e-6))

    pose_batch = predictor.predict(np.asarray(samples, dtype=np.float32))
    _, rot6d_batch = predictor.extract_tcp_pose(pose_batch)
    jacobian = np.zeros((3, 7), dtype=np.float32)
    for joint_idx in range(7):
        rot_plus = rot6d_batch[2 * joint_idx][None, :]
        rot_minus = rot6d_batch[2 * joint_idx + 1][None, :]
        err_plus = orientation_error_vector(rot_plus, target_rot6d[None, :])
        err_minus = orientation_error_vector(rot_minus, target_rot6d[None, :])
        jacobian[:, joint_idx] = (err_plus - err_minus) / deltas[joint_idx]
    return jacobian


def solve_local_pose_goal_joint(
    predictor,
    target_transform,
    q_init,
    q_mins,
    q_maxs,
    collision_checker=None,
    nominal_q=None,
    position_weights=(1.0, 1.0, 1.2),
    position_error_frame="world",
    orientation_weight=1.6,
    finite_difference_eps=1e-4,
    num_steps=90,
    damping=0.08,
    damping_min=0.01,
    damping_max=1.5,
    line_search_scales=(1.0, 0.5, 0.25),
    max_delta_q=0.08,
    nullspace_gain=0.10,
    collision_weight=1.0,
    pos_tolerance=0.015,
    ori_tolerance_deg=8.0,
):
    target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
    q = np.asarray(q_init, dtype=np.float32).copy()
    q_mins = np.asarray(q_mins, dtype=np.float32)
    q_maxs = np.asarray(q_maxs, dtype=np.float32)
    nominal_q = None if nominal_q is None else np.asarray(nominal_q, dtype=np.float32).copy()
    position_weights = np.asarray(position_weights, dtype=np.float32).reshape(3)
    best_q = q.copy()
    best_cost = float("inf")
    best_valid_q = None
    best_valid_cost = float("inf")

    for _ in range(int(num_steps)):
        tcp_pos, tcp_rot6d, jacobian = predictor.compute_tcp_pose_jacobian(q)
        pos_error = (target_pos - tcp_pos).astype(np.float32)
        weighted_pos_error = express_position_delta(pos_error, target_rot6d, frame=position_error_frame)
        ori_error_vec = orientation_error_vector(tcp_rot6d[None, :], target_rot6d[None, :]).astype(np.float32)
        collision_penalty = 0.0 if collision_checker is None else float(collision_checker.collision_penalty(q)[0])
        cost = float(
            np.sum((position_weights * weighted_pos_error) ** 2)
            + (float(orientation_weight) ** 2) * np.sum(ori_error_vec**2)
            + float(collision_weight) * collision_penalty
        )
        if nominal_q is not None:
            cost += 0.02 * float(np.sum((q - nominal_q) ** 2))
        if cost < best_cost:
            best_cost = cost
            best_q = q.copy()
        if collision_checker is None or collision_penalty <= collision_checker.validity_tolerance:
            if cost < best_valid_cost:
                best_valid_cost = cost
                best_valid_q = q.copy()

        if float(np.linalg.norm(pos_error)) <= float(pos_tolerance) and float(np.degrees(np.linalg.norm(ori_error_vec))) <= float(ori_tolerance_deg):
            break

        orientation_jacobian = compute_orientation_jacobian_fd(
            predictor=predictor,
            q_now=q,
            target_rot6d=target_rot6d,
            q_mins=q_mins,
            q_maxs=q_maxs,
            finite_difference_eps=finite_difference_eps,
        )
        position_jacobian = express_position_jacobian(
            jacobian[:3, :].astype(np.float32),
            target_rot6d,
            frame=position_error_frame,
        )
        task_jacobian = np.concatenate([position_jacobian, orientation_jacobian], axis=0)
        task_error = np.concatenate([weighted_pos_error, -ori_error_vec], axis=0).astype(np.float32)
        row_weights = np.concatenate(
            [position_weights, np.full(3, float(orientation_weight), dtype=np.float32)],
            axis=0,
        )
        weighted_jacobian = row_weights[:, None] * task_jacobian
        weighted_error = row_weights * task_error

        regularized_matrix = weighted_jacobian @ weighted_jacobian.T + (float(damping) ** 2) * np.eye(weighted_jacobian.shape[0], dtype=np.float32)
        damped_pseudoinverse = weighted_jacobian.T @ np.linalg.inv(regularized_matrix)
        dq = damped_pseudoinverse @ weighted_error
        if nominal_q is not None and float(nullspace_gain) > 0.0:
            null_projector = np.eye(7, dtype=np.float32) - damped_pseudoinverse @ weighted_jacobian
            dq += float(nullspace_gain) * (null_projector @ (nominal_q - q))
        dq = np.clip(dq.astype(np.float32), -float(max_delta_q), float(max_delta_q))

        candidate_q = None
        candidate_cost = float("inf")
        for scale in line_search_scales:
            q_trial = np.clip(q + float(scale) * dq, q_mins, q_maxs)
            trial_tcp_pos, trial_tcp_rot6d, _ = predictor.compute_tcp_pose_jacobian(q_trial)
            trial_pos_error = (target_pos - trial_tcp_pos).astype(np.float32)
            weighted_trial_pos_error = express_position_delta(
                trial_pos_error,
                target_rot6d,
                frame=position_error_frame,
            )
            trial_ori_error_vec = orientation_error_vector(trial_tcp_rot6d[None, :], target_rot6d[None, :]).astype(np.float32)
            trial_collision_penalty = 0.0 if collision_checker is None else float(collision_checker.collision_penalty(q_trial)[0])
            trial_cost = float(
                np.sum((position_weights * weighted_trial_pos_error) ** 2)
                + (float(orientation_weight) ** 2) * np.sum(trial_ori_error_vec**2)
                + float(collision_weight) * trial_collision_penalty
            )
            if nominal_q is not None:
                trial_cost += 0.02 * float(np.sum((q_trial - nominal_q) ** 2))
            if trial_cost < candidate_cost:
                candidate_cost = trial_cost
                candidate_q = q_trial.copy()

        if candidate_q is None:
            break
        if candidate_cost + 1e-8 < cost:
            q = candidate_q
            damping = max(float(damping_min), float(damping) * 0.75)
        else:
            damping = min(float(damping_max), float(damping) * 1.8)
            if damping >= float(damping_max):
                break
        if np.linalg.norm(dq) < 1e-4:
            break
    return best_valid_q if best_valid_q is not None else best_q


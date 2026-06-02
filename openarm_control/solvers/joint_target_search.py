from __future__ import annotations

import numpy as np

from openarm_control.math.pose import orientation_error, transform_to_pos_rot6d
from openarm_control.solvers.ik import solve_local_pose_goal_joint

# ============================================================================
# 目标关节搜索模块
#
# 主要功能：
#   1. 用随机采样 / elite 更新搜索接近目标 TCP 位姿的关节角；
#   2. 对候选关节角进行位置、姿态、关节偏移、碰撞惩罚综合评分；
#   3. 多次随机初始化并接局部 IK 精修，输出较优目标关节角。
#
# 主要输入：
#   predictor        # Predictor，批量预测关节角对应的 TCP 位姿
#   target_transform # np.ndarray(4, 4)，目标 TCP 位姿
#   q_mins/q_maxs    # np.ndarray(7,)，关节上下限
#   init_q           # np.ndarray(7,)，搜索中心或当前关节角
#   collision_checker# JointSpaceCollisionChecker，碰撞约束
#
# 主要输出：
#   q_solution       # np.ndarray(7,)，候选目标关节角
#   metrics          # dict，候选关节角的评分、位置误差、姿态误差、碰撞惩罚
#
# 调用示例：
#   target_q = solve_target_joint_multistart(predictor, target_transform, q_mins, q_maxs, q_now, checker)
# ============================================================================


def solve_pose_goal_joint(
    predictor,
    target_transform,
    q_mins,
    q_maxs,
    init_q=None,
    collision_checker=None,
    num_samples=640,
    num_iterations=7,
    elite_frac=0.08,
    position_weight=260.0,
    orientation_weight=110.0,
    init_regularization=0.03,
    center_regularization=0.01,
    collision_weight=1.0,
):
    target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
    q_mins = np.asarray(q_mins, dtype=np.float32)
    q_maxs = np.asarray(q_maxs, dtype=np.float32)
    q_center = 0.5 * (q_mins + q_maxs)
    init_q = q_center.copy() if init_q is None else np.asarray(init_q, dtype=np.float32).copy()

    mu = init_q.copy()
    sigma = np.maximum(0.30 * (q_maxs - q_mins), 0.35).astype(np.float32)
    min_sigma = np.full(7, 0.05, dtype=np.float32)
    elite_count = max(12, int(num_samples * elite_frac))

    best_q = init_q.copy()
    best_cost = float("inf")
    best_valid_q = None
    best_valid_cost = float("inf")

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
            float(position_weight) * (pos_err**2)
            + float(orientation_weight) * (ori_err**2)
            + float(init_regularization) * np.sum((samples - init_q[None, :]) ** 2, axis=1)
            + float(center_regularization) * np.sum((samples - q_center[None, :]) ** 2, axis=1)
        )

        if collision_checker is not None:
            collision_cost = collision_checker.collision_penalty(samples)
            cost = cost + float(collision_weight) * collision_cost
            valid_mask = collision_cost <= collision_checker.validity_tolerance
        else:
            valid_mask = np.ones(samples.shape[0], dtype=bool)

        best_idx = int(np.argmin(cost))
        if float(cost[best_idx]) < best_cost:
            best_cost = float(cost[best_idx])
            best_q = samples[best_idx].copy()

        if np.any(valid_mask):
            valid_indices = np.where(valid_mask)[0]
            valid_best_idx = int(valid_indices[np.argmin(cost[valid_mask])])
            if float(cost[valid_best_idx]) < best_valid_cost:
                best_valid_cost = float(cost[valid_best_idx])
                best_valid_q = samples[valid_best_idx].copy()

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
    ori_err = float(np.degrees(orientation_error(tcp_rot6d, target_rot6d)[0]))
    return q_solution.astype(np.float32), {
        "best_pos_err": pos_err,
        "best_ori_err_deg": ori_err,
        "collision_free": bool(collision_checker.is_state_valid(q_solution)) if collision_checker is not None else True,
    }


def score_joint_target_candidate(
    predictor,
    q_candidate,
    target_pos,
    target_rot6d,
    target_q=None,
    collision_checker=None,
):
    q_candidate = np.asarray(q_candidate, dtype=np.float32).reshape(7)
    pose_batch = predictor.predict(q_candidate[None, :])
    tcp_pos, tcp_rot6d = predictor.extract_tcp_pose(pose_batch)
    pos_err = float(np.linalg.norm(tcp_pos[0] - target_pos))
    ori_err = float(orientation_error(tcp_rot6d, target_rot6d)[0])
    joint_err = 0.0 if target_q is None else float(np.linalg.norm(q_candidate - target_q))
    collision_penalty = 0.0 if collision_checker is None else float(collision_checker.collision_penalty(q_candidate)[0])
    score = 220.0 * (pos_err**2) + 140.0 * (ori_err**2) + 28.0 * (joint_err**2) + collision_penalty
    return {
        "score": score,
        "pos_err": pos_err,
        "ori_err": ori_err,
        "joint_err": joint_err,
        "collision_penalty": collision_penalty,
    }


def solve_target_joint_multistart(
    predictor,
    target_transform,
    q_mins,
    q_maxs,
    init_q,
    collision_checker,
    num_trials=4,
):
    init_q = np.asarray(init_q, dtype=np.float32).copy()
    target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
    best_q = None
    best_score = float("inf")

    for _ in range(int(num_trials)):
        sampled_q, _ = solve_pose_goal_joint(
            predictor=predictor,
            target_transform=target_transform,
            q_mins=q_mins,
            q_maxs=q_maxs,
            init_q=init_q,
            collision_checker=collision_checker,
            num_samples=1024,
            num_iterations=10,
            position_weight=320.0,
            orientation_weight=160.0,
            init_regularization=0.02,
            center_regularization=0.008,
            collision_weight=1.0,
        )
        refined_q = solve_local_pose_goal_joint(
            predictor=predictor,
            target_transform=target_transform,
            q_init=sampled_q,
            q_mins=q_mins,
            q_maxs=q_maxs,
            collision_checker=collision_checker,
            nominal_q=init_q,
            orientation_weight=2.0,
            num_steps=140,
        )
        metrics = score_joint_target_candidate(
            predictor=predictor,
            q_candidate=refined_q,
            target_pos=target_pos,
            target_rot6d=target_rot6d,
            target_q=None,
            collision_checker=collision_checker,
        )
        score = metrics["pos_err"] + 0.03 * float(np.degrees(metrics["ori_err"])) + 0.05 * metrics["collision_penalty"]
        if score < best_score:
            best_score = score
            best_q = refined_q.copy()

    return init_q.copy() if best_q is None else best_q.astype(np.float32)


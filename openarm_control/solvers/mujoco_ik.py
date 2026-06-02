from __future__ import annotations

import mujoco
import numpy as np

from openarm_control.math.pose import (
    express_position_delta,
    express_position_jacobian,
    orientation_error_vector,
    transform_to_pos_rot6d,
)
from openarm_control.scene_utils import get_body_transform

# ============================================================================
# MuJoCo 模型 IK 求解模块
#
# 主要功能：
#   使用 MuJoCo 真实模型雅可比进行位姿 IK。该模块只用于仿真调试或对照实验；
#   当前真实抓取流程默认不依赖该求解器。
#
# 主要输入：
#   model/data       # mujoco.MjModel / mujoco.MjData
#   tcp_body_name    # str，TCP body 名称
#   q_init           # np.ndarray(7,)，IK 初始关节角
#   qpos_indices     # list[int]，左臂关节 qpos 索引
#   dof_indices      # list[int]，左臂关节 dof 索引
#   target_transform # np.ndarray(4, 4)，目标 TCP 位姿
#
# 主要输出：
#   q_solution       # np.ndarray(7,)，MuJoCo 雅可比 IK 求解出的关节角
#
# 调用示例：
#   q_debug = solve_model_pose_goal_joint(model, data, tcp_body_name, q_init, qpos_indices, dof_indices, ...)
# ============================================================================


def solve_model_pose_goal_joint(
    model,
    data,
    tcp_body_name,
    q_init,
    qpos_indices,
    dof_indices,
    q_mins,
    q_maxs,
    target_transform,
    nominal_q=None,
    position_weights=(1.0, 1.0, 1.2),
    position_error_frame="world",
    orientation_weight=0.4,
    num_steps=90,
    damping=0.04,
    damping_min=0.01,
    damping_max=1.5,
    line_search_scales=(1.0, 0.5, 0.25),
    max_delta_q=0.03,
    nullspace_gain=0.0,
    pos_tolerance=0.01,
    ori_tolerance_deg=15.0,
):
    target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
    q = np.asarray(q_init, dtype=np.float32).copy()
    q_mins = np.asarray(q_mins, dtype=np.float32)
    q_maxs = np.asarray(q_maxs, dtype=np.float32)
    nominal_q = None if nominal_q is None else np.asarray(nominal_q, dtype=np.float32).copy()
    position_weights = np.asarray(position_weights, dtype=np.float32).reshape(3)
    tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tcp_body_name)
    if tcp_body_id < 0:
        raise ValueError(f"MuJoCo model is missing TCP body '{tcp_body_name}'.")

    original_qpos = data.qpos.copy()
    original_qvel = data.qvel.copy()
    original_time = float(data.time)
    best_q = q.copy()
    best_cost = float("inf")

    def apply_q(candidate_q):
        data.qpos[:] = original_qpos
        data.qvel[:] = 0.0
        for qpos_index, q_value in zip(qpos_indices, candidate_q):
            data.qpos[qpos_index] = q_value
        data.time = original_time
        mujoco.mj_forward(model, data)

    try:
        for _ in range(int(num_steps)):
            apply_q(q)
            tcp_transform = get_body_transform(model, data, tcp_body_name)
            tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
            pos_error = (target_pos - tcp_pos).astype(np.float32)
            weighted_pos_error = express_position_delta(pos_error, target_rot6d, frame=position_error_frame)
            ori_error_vec = orientation_error_vector(tcp_rot6d[None, :], target_rot6d[None, :]).astype(np.float32)
            cost = float(
                np.sum((position_weights * weighted_pos_error) ** 2)
                + (float(orientation_weight) ** 2) * np.sum(ori_error_vec**2)
            )
            if nominal_q is not None:
                cost += 0.01 * float(np.sum((q - nominal_q) ** 2))
            if cost < best_cost:
                best_cost = cost
                best_q = q.copy()

            if (
                float(np.linalg.norm(pos_error)) <= float(pos_tolerance)
                and float(np.degrees(np.linalg.norm(ori_error_vec))) <= float(ori_tolerance_deg)
            ):
                break

            jacp = np.zeros((3, model.nv), dtype=np.float64)
            jacr = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jacBody(model, data, jacp, jacr, tcp_body_id)
            position_jacobian = express_position_jacobian(
                jacp[:, dof_indices].astype(np.float32),
                target_rot6d,
                frame=position_error_frame,
            )
            task_jacobian = np.concatenate([position_jacobian, jacr[:, dof_indices].astype(np.float32)], axis=0)
            task_error = np.concatenate([weighted_pos_error, -ori_error_vec], axis=0).astype(np.float32)
            row_weights = np.concatenate(
                [position_weights, np.full(3, float(orientation_weight), dtype=np.float32)],
                axis=0,
            )
            weighted_jacobian = row_weights[:, None] * task_jacobian
            weighted_error = row_weights * task_error
            regularized_matrix = weighted_jacobian @ weighted_jacobian.T + (float(damping) ** 2) * np.eye(
                weighted_jacobian.shape[0],
                dtype=np.float32,
            )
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
                apply_q(q_trial)
                trial_transform = get_body_transform(model, data, tcp_body_name)
                trial_pos, trial_rot6d = transform_to_pos_rot6d(trial_transform)
                trial_pos_error = (target_pos - trial_pos).astype(np.float32)
                weighted_trial_pos_error = express_position_delta(
                    trial_pos_error,
                    target_rot6d,
                    frame=position_error_frame,
                )
                trial_ori_error_vec = orientation_error_vector(
                    trial_rot6d[None, :],
                    target_rot6d[None, :],
                ).astype(np.float32)
                trial_cost = float(
                    np.sum((position_weights * weighted_trial_pos_error) ** 2)
                    + (float(orientation_weight) ** 2) * np.sum(trial_ori_error_vec**2)
                )
                if nominal_q is not None:
                    trial_cost += 0.01 * float(np.sum((q_trial - nominal_q) ** 2))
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
    finally:
        data.qpos[:] = original_qpos
        data.qvel[:] = original_qvel
        data.time = original_time
        mujoco.mj_forward(model, data)

    return best_q

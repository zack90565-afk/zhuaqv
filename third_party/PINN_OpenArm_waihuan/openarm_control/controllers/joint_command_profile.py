"""关节目标速度规划工具。

输入:
- 当前关节状态、目标关节状态、误差大小和外环周期。

输出:
- 更平滑的目标关节速度计划，用于连接外环目标与内环跟踪。
"""

from __future__ import annotations

import numpy as np


def compute_target_dq_schedule(
    pos_err_now,
    q_now,
    dq_now,
    q_target,
    command_dt,
    far_pos_threshold,
    near_pos_threshold,
    q_error_gain,
    dq_max_far,
    dq_max_near,
    dq_pt1_tau,
    dq_acc_limit,
):
    """根据当前误差生成目标关节速度计划。

    输入:
    - 当前关节、目标关节、位置误差和控制周期。

    输出:
    - 更平滑且带限幅的目标关节速度数组。
    """

    q_now = np.asarray(q_now, dtype=np.float64)
    dq_now = np.asarray(dq_now, dtype=np.float64)
    q_target = np.asarray(q_target, dtype=np.float64)
    if q_now.shape != (7,) or dq_now.shape != (7,) or q_target.shape != (7,):
        raise ValueError("q_now, dq_now, and q_target must all have shape (7,)")

    command_dt = max(float(command_dt), 1e-6)
    far_pos_threshold = float(far_pos_threshold)
    near_pos_threshold = float(near_pos_threshold)
    if far_pos_threshold <= near_pos_threshold:
        raise ValueError("far_pos_threshold must be greater than near_pos_threshold")

    pos_err_now = float(pos_err_now)
    blend = np.clip(
        (pos_err_now - near_pos_threshold) / (far_pos_threshold - near_pos_threshold),
        0.0,
        1.0,
    )
    dq_clip = float(dq_max_near) + blend * (float(dq_max_far) - float(dq_max_near))

    raw_dq = float(q_error_gain) * (q_target - q_now) / command_dt
    raw_dq = np.clip(raw_dq, -dq_clip, dq_clip)

    alpha = np.clip(command_dt / (float(dq_pt1_tau) + command_dt), 0.0, 1.0)
    filtered_dq = dq_now + alpha * (raw_dq - dq_now)

    max_delta_dq = max(float(dq_acc_limit), 1e-6) * command_dt
    filtered_dq = np.clip(filtered_dq, dq_now - max_delta_dq, dq_now + max_delta_dq)
    return filtered_dq.astype(np.float64)

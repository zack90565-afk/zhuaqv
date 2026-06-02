from __future__ import annotations

import mujoco
import numpy as np

from openarm_control.math.pose import orientation_error, transform_to_pos_rot6d
from openarm_control.robot.openarm_constants import LEFT_JOINT_NAMES
from openarm_control.scene_utils import get_body_transform

# ============================================================================
# OpenArm 状态读写模块
#
# 主要功能：
#   1. 从 MuJoCo data 中读取左臂 7 维关节角；
#   2. 将左臂关节角直接写入 MuJoCo 状态并 forward；
#   3. 在不改变外部状态的前提下评估候选关节角的 TCP 位姿误差。
#
# 主要输入：
#   model            # mujoco.MjModel，仿真模型
#   data             # mujoco.MjData，仿真状态
#   q                # np.ndarray(7,)，左臂关节角
#   qpos_indices     # list[int]，左臂关节在 data.qpos 中的索引
#   target_transform # np.ndarray(4, 4)，目标 TCP 齐次变换
#
# 主要输出：
#   q                # np.ndarray(7,)，当前左臂关节角
#   metrics          # dict，包含 pos_err 和 ori_err_deg
#
# 调用示例：
#   q_now = current_left_q(model, data)
#   set_left_arm_configuration(model, data, q_target, qpos_indices)
# ============================================================================


def current_left_q(model, data):
    q = np.zeros(7, dtype=np.float32)
    for idx, joint_name in enumerate(LEFT_JOINT_NAMES):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        q[idx] = data.qpos[model.jnt_qposadr[joint_id]]
    return q


def set_left_arm_configuration(model, data, q, qpos_indices):
    data.qvel[:] = 0.0
    for qpos_index, q_value in zip(qpos_indices, q):
        data.qpos[qpos_index] = q_value
    mujoco.mj_forward(model, data)


def evaluate_model_target_pose_error(model, data, tcp_body_name, qpos_indices, q_candidate, target_transform):
    original_qpos = data.qpos.copy()
    original_qvel = data.qvel.copy()
    original_time = float(data.time)
    try:
        data.qvel[:] = 0.0
        for qpos_index, q_value in zip(qpos_indices, np.asarray(q_candidate, dtype=np.float32)):
            data.qpos[qpos_index] = q_value
        mujoco.mj_forward(model, data)
        tcp_transform = get_body_transform(model, data, tcp_body_name)
        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
        target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
        return {
            "pos_err": float(np.linalg.norm(tcp_pos - target_pos)),
            "ori_err_deg": float(np.degrees(orientation_error(tcp_rot6d[None, :], target_rot6d)[0])),
        }
    finally:
        data.qpos[:] = original_qpos
        data.qvel[:] = original_qvel
        data.time = original_time
        mujoco.mj_forward(model, data)

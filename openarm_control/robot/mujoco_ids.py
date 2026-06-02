from __future__ import annotations

import mujoco
import numpy as np

# ============================================================================
# MuJoCo ID 解析模块
#
# 主要功能：
#   1. 根据 joint/actuator 名称解析 MuJoCo 内部 id；
#   2. 提取关节在 data.qpos 和 data.qvel 中的索引；
#   3. 读取执行器控制量上下限。
#
# 主要输入：
#   model          # mujoco.MjModel，仿真模型
#   joint_names    # list[str]，关节名称
#   actuator_names # list[str]，执行器名称
#   actuator_ids   # list[int]，执行器 id
#
# 主要输出：
#   ids            # dict，joint_ids/actuator_ids/q_indices/dof_indices
#   ctrl_mins      # np.ndarray(N,)，控制量下限
#   ctrl_maxs      # np.ndarray(N,)，控制量上限
#
# 调用示例：
#   ids = resolve_joint_actuator_ids(model, joint_names, actuator_names)
#   ctrl_mins, ctrl_maxs = get_ctrl_limits(model, ids["actuator_ids"])
# ============================================================================


def resolve_joint_actuator_ids(model, joint_names, actuator_names):
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    actuator_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in actuator_names]
    if min(joint_ids) < 0 or min(actuator_ids) < 0:
        raise ValueError("MuJoCo model is missing required joints or actuators.")
    return {
        "joint_ids": joint_ids,
        "actuator_ids": actuator_ids,
        "q_indices": [int(model.jnt_qposadr[joint_id]) for joint_id in joint_ids],
        "dof_indices": [int(model.jnt_dofadr[joint_id]) for joint_id in joint_ids],
    }


def get_ctrl_limits(model, actuator_ids):
    ctrl_mins = []
    ctrl_maxs = []
    for actuator_id in actuator_ids:
        if model.actuator_ctrllimited[actuator_id]:
            ctrl_min, ctrl_max = model.actuator_ctrlrange[actuator_id]
        else:
            ctrl_min, ctrl_max = -50.0, 50.0
        ctrl_mins.append(ctrl_min)
        ctrl_maxs.append(ctrl_max)
    return np.asarray(ctrl_mins, dtype=np.float64), np.asarray(ctrl_maxs, dtype=np.float64)


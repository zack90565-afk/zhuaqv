from __future__ import annotations

import mujoco
import numpy as np

from openarm_control.robot.mujoco_ids import get_ctrl_limits, resolve_joint_actuator_ids
from openarm_control.robot.openarm_constants import (
    DEFAULT_INNER_KD,
    DEFAULT_INNER_KP,
    LEFT_ACTUATOR_NAMES,
    LEFT_JOINT_NAMES,
)

# ============================================================================
# 计算力矩内环控制器模块
#
# 主要功能：
#   1. 根据目标关节角/速度计算关节力矩；
#   2. 使用 MuJoCo 质量矩阵和偏置力做简单重力/惯性补偿；
#   3. 在指定 duration 内线性插值关节目标并推进 MuJoCo 仿真。
#
# 主要输入：
#   model      # mujoco.MjModel，仿真模型
#   data       # mujoco.MjData，仿真状态
#   ids        # dict，joint_ids/actuator_ids/q_indices/dof_indices
#   target_q   # np.ndarray(N,)，目标关节角
#   target_dq  # np.ndarray(N,)，目标关节速度
#
# 主要输出：
#   torque     # np.ndarray(N,)，裁剪后的关节控制力矩
#   elapsed    # float，实际推进的仿真时间
#
# 调用示例：
#   controller = LeftArmInnerLoopController(model, data)
#   controller.step_to_joint_target(target_q, duration=0.10)
# ============================================================================


class ComputedTorqueController:
    def __init__(self, model, data, ids, kp, kd):
        self.model = model
        self.data = data
        self.ids = ids
        self.kp = np.asarray(kp, dtype=np.float64)
        self.kd = np.asarray(kd, dtype=np.float64)
        self.ctrl_mins, self.ctrl_maxs = get_ctrl_limits(model, self.ids["actuator_ids"])
        self._full_mass = np.zeros((model.nv, model.nv), dtype=np.float64)

    def get_joint_state(self):
        q = self.data.qpos[self.ids["q_indices"]].copy()
        dq = self.data.qvel[self.ids["dof_indices"]].copy()
        return q, dq

    def compute_torque(self, target_q, target_dq):
        target_q = np.asarray(target_q, dtype=np.float64)
        target_dq = np.asarray(target_dq, dtype=np.float64)
        expected_shape = (len(self.ids["q_indices"]),)
        if target_q.shape != expected_shape or target_dq.shape != expected_shape:
            raise ValueError(f"target_q and target_dq must both have shape {expected_shape}")

        q_now, dq_now = self.get_joint_state()
        gravity_comp = self.data.qfrc_bias[self.ids["dof_indices"]].copy()
        mujoco.mj_fullM(self.model, self._full_mass, self.data.qM)
        mass_sub = self._full_mass[np.ix_(self.ids["dof_indices"], self.ids["dof_indices"])]
        qdd_des = self.kp * (target_q - q_now) + self.kd * (target_dq - dq_now)
        torque = gravity_comp + mass_sub @ qdd_des
        return np.clip(torque, self.ctrl_mins, self.ctrl_maxs)

    def apply_torque(self, torque):
        self.data.ctrl[self.ids["actuator_ids"]] = np.asarray(torque, dtype=np.float64)

    def step_to_joint_target(
        self,
        target_q,
        target_dq=None,
        duration=0.05,
        render_callback=None,
        control_callback=None,
        step_callback=None,
    ):
        target_q = np.asarray(target_q, dtype=np.float64)
        expected_shape = (len(self.ids["q_indices"]),)
        if target_q.shape != expected_shape:
            raise ValueError(f"target_q must have shape {expected_shape}")

        sim_dt = float(self.model.opt.timestep)
        num_steps = max(1, int(np.ceil(float(duration) / sim_dt)))
        q_start, _ = self.get_joint_state()
        if target_dq is None:
            target_dq = (target_q - q_start) / max(float(duration), sim_dt)
        else:
            target_dq = np.asarray(target_dq, dtype=np.float64)
        if target_dq.shape != expected_shape:
            raise ValueError(f"target_dq must have shape {expected_shape}")
        for step_idx in range(num_steps):
            alpha = (step_idx + 1) / num_steps
            q_ref = (1.0 - alpha) * q_start + alpha * target_q
            torque = self.compute_torque(q_ref, target_dq)
            self.apply_torque(torque)
            if control_callback is not None:
                control_callback()
            mujoco.mj_step(self.model, self.data)
            if step_callback is not None:
                step_callback()
            if render_callback is not None:
                render_callback()
        return num_steps * sim_dt


class LeftArmInnerLoopController(ComputedTorqueController):
    def __init__(self, model, data, kp=None, kd=None):
        ids = get_left_arm_ids(model)
        super().__init__(
            model=model,
            data=data,
            ids=ids,
            kp=DEFAULT_INNER_KP.copy() if kp is None else np.asarray(kp, dtype=np.float64),
            kd=DEFAULT_INNER_KD.copy() if kd is None else np.asarray(kd, dtype=np.float64),
        )


def get_left_arm_ids(model):
    return resolve_joint_actuator_ids(model, LEFT_JOINT_NAMES, LEFT_ACTUATOR_NAMES)

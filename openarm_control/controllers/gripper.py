from __future__ import annotations

import numpy as np

from openarm_control.robot.mujoco_ids import get_ctrl_limits, resolve_joint_actuator_ids
from openarm_control.robot.openarm_constants import LEFT_FINGER_ACTUATOR_NAMES, LEFT_FINGER_JOINT_NAMES

# ============================================================================
# 平行夹爪控制器模块
#
# 主要功能：
#   1. 读取夹爪左右手指关节状态；
#   2. 将总开口宽度转换为多个手指执行器目标；
#   3. 提供全开、全闭和指定开口三种控制接口。
#
# 主要输入：
#   model          # mujoco.MjModel，仿真模型
#   data           # mujoco.MjData，仿真状态
#   joint_names    # list[str]，夹爪关节名称
#   actuator_names # list[str]，夹爪执行器名称
#   aperture_value # float，目标总开口宽度
#
# 主要输出：
#   q/dq           # np.ndarray(N,)，夹爪关节角和速度
#   aperture       # float，当前总开口宽度
#   ctrl_values    # 写入 data.ctrl 的手指控制目标
#
# 调用示例：
#   gripper = LeftGripperController(model, data)
#   gripper.set_aperture_target(0.04)
# ============================================================================


class ParallelGripperController:
    def __init__(self, model, data, joint_names, actuator_names):
        self.model = model
        self.data = data
        self.ids = resolve_joint_actuator_ids(model, joint_names, actuator_names)
        self.joint_ids = self.ids["joint_ids"]
        self.actuator_ids = self.ids["actuator_ids"]
        self.q_indices = self.ids["q_indices"]
        self.dof_indices = self.ids["dof_indices"]
        self.ctrl_mins, self.ctrl_maxs = get_ctrl_limits(model, self.actuator_ids)

    def get_joint_state(self):
        q = self.data.qpos[self.q_indices].copy()
        dq = self.data.qvel[self.dof_indices].copy()
        return q, dq

    def get_aperture(self):
        q, _ = self.get_joint_state()
        return float(np.sum(q))

    def get_aperture_limits(self):
        return float(np.sum(self.ctrl_mins)), float(np.sum(self.ctrl_maxs))

    def set_aperture_target(self, aperture_value):
        aperture_value = float(np.clip(aperture_value, np.sum(self.ctrl_mins), np.sum(self.ctrl_maxs)))
        per_finger = aperture_value / max(1, len(self.actuator_ids))
        ctrl_values = np.clip(
            np.full(len(self.actuator_ids), per_finger, dtype=np.float64),
            self.ctrl_mins,
            self.ctrl_maxs,
        )
        self.data.ctrl[self.actuator_ids] = ctrl_values

    def set_fully_open(self):
        _, aperture_max = self.get_aperture_limits()
        self.set_aperture_target(aperture_max)

    def set_fully_closed(self):
        aperture_min, _ = self.get_aperture_limits()
        self.set_aperture_target(aperture_min)


class LeftGripperController(ParallelGripperController):
    def __init__(self, model, data):
        super().__init__(
            model=model,
            data=data,
            joint_names=LEFT_FINGER_JOINT_NAMES,
            actuator_names=LEFT_FINGER_ACTUATOR_NAMES,
        )


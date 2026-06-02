from __future__ import annotations

import numpy as np


def hold_arm_at_q(inner_loop, hold_q, command_dt, render_callback=None, control_callback=None, step_callback=None):
    """保持机械臂关节角不变，可同时执行夹爪控制回调。"""
    return inner_loop.step_to_joint_target(
        target_q=hold_q,
        target_dq=np.zeros(7, dtype=np.float64),
        duration=command_dt,
        render_callback=render_callback,
        control_callback=control_callback,
        step_callback=step_callback,
    )


def move_to_joint_target(inner_loop, target_q, command_dt, render_callback=None, control_callback=None, step_callback=None):
    """执行一个关节目标。"""
    return inner_loop.step_to_joint_target(
        target_q=target_q,
        duration=command_dt,
        render_callback=render_callback,
        control_callback=control_callback,
        step_callback=step_callback,
    )


def open_gripper(gripper):
    """夹爪打开到最大开口。"""
    gripper.set_fully_open()


def close_gripper(gripper):
    """夹爪闭合到最小开口。"""
    gripper.set_fully_closed()


def set_gripper_aperture(gripper, aperture):
    """把夹爪目标开口设置为指定值。"""
    gripper.set_aperture_target(aperture)

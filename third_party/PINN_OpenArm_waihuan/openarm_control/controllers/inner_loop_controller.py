"""左臂内环关节控制器。

输入：
- MuJoCo 模型 `model` 与仿真状态 `data`。
- 7 维关节目标位置/速度，或由轨迹插值器生成的参考轨迹段。

输出：
- 每个仿真步的关节控制力矩。
- 轨迹执行后的关节状态、最终参考值和可选的逐步日志。
"""

from __future__ import annotations

import mujoco
import numpy as np


LEFT_JOINT_NAMES = [f"openarm_left_joint{i}" for i in range(1, 8)]
LEFT_ACTUATOR_NAMES = [f"left_joint{i}_ctrl" for i in range(1, 8)]

INNER_KP = np.array([420.0, 420.0, 280.0, 220.0, 900.0, 720.0, 640.0], dtype=np.float64)
INNER_KD = np.array([36.0, 36.0, 24.0, 18.0, 65.0, 52.0, 42.0], dtype=np.float64)


def get_left_arm_ids(model):
    """读取左臂关节与执行器索引。

    输入：
    - `model`：MuJoCo 模型对象。

    输出：
    - 包含关节 ID、执行器 ID、`qpos` 索引与 `qvel/dof` 索引的字典。
    """

    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in LEFT_JOINT_NAMES]
    actuator_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in LEFT_ACTUATOR_NAMES]
    if min(joint_ids) < 0 or min(actuator_ids) < 0:
        raise ValueError("MuJoCo model is missing left-arm joints or actuators.")

    q_indices = [int(model.jnt_qposadr[joint_id]) for joint_id in joint_ids]
    dof_indices = [int(model.jnt_dofadr[joint_id]) for joint_id in joint_ids]
    return {
        "joint_ids": joint_ids,
        "actuator_ids": actuator_ids,
        "q_indices": q_indices,
        "dof_indices": dof_indices,
    }


def get_ctrl_limits(model, actuator_ids):
    """读取执行器控制限幅。

    输入：
    - `model`：MuJoCo 模型对象。
    - `actuator_ids`：左臂执行器 ID 列表。

    输出：
    - `(ctrl_mins, ctrl_maxs)`：控制下限和上限数组。
    """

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


class LeftArmInnerLoopController:
    """左臂关节空间内环控制器。

    输入：
    - `model`、`data`：MuJoCo 运行时对象。
    - `kp`、`kd`：可选的 7 维 PD 增益。

    输出：
    - 提供读取关节状态、计算力矩、执行目标点和执行轨迹段的方法。
    """

    def __init__(self, model, data, kp=None, kd=None):
        """初始化左臂关节控制器。

        输入：
        - `model`、`data`：MuJoCo 模型与仿真状态。
        - `kp`、`kd`：可选的自定义增益。

        输出：
        - 无返回值；在实例内部缓存索引、限幅和质量矩阵工作区。
        """

        self.model = model
        self.data = data
        self.ids = get_left_arm_ids(model)
        self.kp = INNER_KP.copy() if kp is None else np.asarray(kp, dtype=np.float64)
        self.kd = INNER_KD.copy() if kd is None else np.asarray(kd, dtype=np.float64)
        self.ctrl_mins, self.ctrl_maxs = get_ctrl_limits(model, self.ids["actuator_ids"])
        self._full_mass = np.zeros((model.nv, model.nv), dtype=np.float64)

    def get_joint_state(self):
        """读取当前左臂关节状态。

        输入：
        - 无。

        输出：
        - `(q, dq)`：当前 7 维关节角与关节角速度。
        """

        q = self.data.qpos[self.ids["q_indices"]].copy()
        dq = self.data.qvel[self.ids["dof_indices"]].copy()
        return q, dq

    def compute_torque(self, target_q, target_dq):
        """根据目标关节状态计算补偿后的 PD 力矩。

        输入：
        - `target_q`：7 维目标关节角。
        - `target_dq`：7 维目标关节角速度。

        输出：
        - `torque`：经过执行器限幅后的 7 维控制力矩。
        """

        target_q = np.asarray(target_q, dtype=np.float64)
        target_dq = np.asarray(target_dq, dtype=np.float64)
        if target_q.shape != (7,) or target_dq.shape != (7,):
            raise ValueError("target_q and target_dq must both have shape (7,)")

        q_now, dq_now = self.get_joint_state()
        gravity_comp = self.data.qfrc_bias[self.ids["dof_indices"]].copy()
        mujoco.mj_fullM(self.model, self._full_mass, self.data.qM)
        mass_sub = self._full_mass[np.ix_(self.ids["dof_indices"], self.ids["dof_indices"])]

        qdd_des = self.kp * (target_q - q_now) + self.kd * (target_dq - dq_now)
        torque = gravity_comp + mass_sub @ qdd_des
        return np.clip(torque, self.ctrl_mins, self.ctrl_maxs)

    def apply_torque(self, torque):
        """将力矩写入 MuJoCo 控制输入。

        输入：
        - `torque`：7 维关节控制力矩。

        输出：
        - 无；直接修改 `data.ctrl`。
        """

        torque = np.asarray(torque, dtype=np.float64)
        self.data.ctrl[self.ids["actuator_ids"]] = torque

    def clear_torque(self):
        """清空左臂执行器控制输入。

        输入：
        - 无。

        输出：
        - 无；将左臂执行器控制量置零。
        """

        self.data.ctrl[self.ids["actuator_ids"]] = 0.0

    def step_to_joint_target(self, target_q, target_dq=None, duration=0.05, render_callback=None):
        """在给定时长内平滑走到目标关节状态。

        输入：
        - `target_q`：目标关节角。
        - `target_dq`：目标关节角速度，默认全零。
        - `duration`：执行时长，单位秒。
        - `render_callback`：可选渲染回调。

        输出：
        - `elapsed`：实际执行的仿真时长。
        """

        target_q = np.asarray(target_q, dtype=np.float64)
        if target_dq is None:
            target_dq = np.zeros_like(target_q)
        else:
            target_dq = np.asarray(target_dq, dtype=np.float64)

        if target_q.shape != (7,) or target_dq.shape != (7,):
            raise ValueError("target_q and target_dq must both have shape (7,)")

        sim_dt = float(self.model.opt.timestep)
        num_steps = max(1, int(np.ceil(float(duration) / sim_dt)))
        dt = num_steps * sim_dt

        q_start, _ = self.get_joint_state()
        for step_idx in range(num_steps):
            alpha = (step_idx + 1) / num_steps
            q_ref = (1.0 - alpha) * q_start + alpha * target_q
            torque = self.compute_torque(q_ref, target_dq)
            self.apply_torque(torque)
            mujoco.mj_step(self.model, self.data)
            if render_callback is not None:
                render_callback()
        return dt

    def run_segment(self, q_ref, dq_ref, duration, render_callback=None, step_logger=None):
        """用固定参考值执行一段内环控制。

        输入：
        - `q_ref`、`dq_ref`：这一段内保持不变的目标关节状态。
        - `duration`：执行时长，单位秒。
        - `render_callback`：可选渲染回调。
        - `step_logger`：可选日志回调，接收单步控制载荷。

        输出：
        - `elapsed`：实际执行时长。
        """

        q_ref = np.asarray(q_ref, dtype=np.float64)
        dq_ref = np.asarray(dq_ref, dtype=np.float64)
        if q_ref.shape != (7,) or dq_ref.shape != (7,):
            raise ValueError("q_ref and dq_ref must both have shape (7,)")

        sim_dt = float(self.model.opt.timestep)
        num_steps = max(1, int(np.ceil(float(duration) / sim_dt)))
        elapsed = 0.0
        for inner_step in range(num_steps):
            q_now, dq_now = self.get_joint_state()
            torque = self.compute_torque(q_ref, dq_ref)
            self.apply_torque(torque)
            mujoco.mj_step(self.model, self.data)
            elapsed += sim_dt
            q_actual, dq_actual = self.get_joint_state()

            if step_logger is not None:
                step_logger(
                    {
                        "sim_time": float(self.data.time),
                        "inner_step": inner_step,
                        "q_ref": q_ref.copy(),
                        "dq_ref": dq_ref.copy(),
                        "q_actual": q_actual.copy(),
                        "dq_actual": dq_actual.copy(),
                        "q_err": q_ref - q_actual,
                        "dq_err": dq_ref - dq_actual,
                        "tau_cmd": torque.copy(),
                    }
                )

            if render_callback is not None:
                render_callback()

        return elapsed

    def step_reference_trajectory(self, trajectory_segment, render_callback=None, step_callback=None):
        """执行一段关节参考轨迹，并兼容旧主流程接口。

        输入：
        - `trajectory_segment`：带 `duration` 和 `sample(t)` 方法的轨迹段对象。
        - `render_callback`：可选渲染回调。
        - `step_callback`：可选逐步日志回调，接收与 CSV 记录兼容的字典。

        输出：
        - 字典，包含：
          `torque`：最后一步控制力矩；
          `q_after` / `dq_after`：轨迹执行后的关节状态；
          `q_ref` / `dq_ref`：最后一步参考值；
          `elapsed`：实际执行时长。
        """

        if not hasattr(trajectory_segment, "sample") or not hasattr(trajectory_segment, "duration"):
            raise TypeError("trajectory_segment must provide 'duration' and 'sample(t)'.")

        sim_dt = float(self.model.opt.timestep)
        duration = float(trajectory_segment.duration)
        num_steps = max(1, int(np.ceil(duration / sim_dt)))
        elapsed = 0.0
        last_torque = np.zeros(7, dtype=np.float64)
        last_q_ref = None
        last_dq_ref = None

        for inner_step in range(num_steps):
            sample_time = min((inner_step + 1) * sim_dt, duration)
            q_ref, dq_ref = trajectory_segment.sample(sample_time)
            q_ref = np.asarray(q_ref, dtype=np.float64).reshape(7)
            dq_ref = np.asarray(dq_ref, dtype=np.float64).reshape(7)

            q_actual_before, dq_actual_before = self.get_joint_state()
            torque = self.compute_torque(q_ref, dq_ref)
            self.apply_torque(torque)
            mujoco.mj_step(self.model, self.data)
            elapsed += sim_dt
            q_actual_after, dq_actual_after = self.get_joint_state()

            if step_callback is not None:
                step_callback(
                    {
                        "sim_time": float(self.data.time),
                        "inner_step": int(inner_step),
                        "q_ref": q_ref.copy(),
                        "dq_ref": dq_ref.copy(),
                        "q_actual": q_actual_after.copy(),
                        "dq_actual": dq_actual_after.copy(),
                        "q_err": (q_ref - q_actual_after).copy(),
                        "dq_err": (dq_ref - dq_actual_after).copy(),
                        "tau_cmd": torque.copy(),
                        "q_actual_before": q_actual_before.copy(),
                        "dq_actual_before": dq_actual_before.copy(),
                    }
                )

            if render_callback is not None:
                render_callback()

            last_torque = torque.copy()
            last_q_ref = q_ref.copy()
            last_dq_ref = dq_ref.copy()

        if last_q_ref is None or last_dq_ref is None:
            last_q_ref, last_dq_ref = trajectory_segment.sample(duration)
            last_q_ref = np.asarray(last_q_ref, dtype=np.float64).reshape(7)
            last_dq_ref = np.asarray(last_dq_ref, dtype=np.float64).reshape(7)

        q_after, dq_after = self.get_joint_state()
        return {
            "torque": last_torque,
            "q_after": q_after,
            "dq_after": dq_after,
            "q_ref": last_q_ref,
            "dq_ref": last_dq_ref,
            "elapsed": float(elapsed),
        }

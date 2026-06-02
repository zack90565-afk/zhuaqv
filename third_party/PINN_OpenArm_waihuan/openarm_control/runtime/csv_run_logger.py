"""抓取流程 CSV 日志工具。

输入:
- 外环控制循环、内环控制器和抓取状态机产生的关节、位姿、误差与力矩数据。
- 结果输出目录和实验标签。

输出:
- 结构化的运行日志目录。
- 便于后处理绘图和问题定位的 outer loop / inner loop CSV 文件。
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np


def rotation_matrix_to_quaternion(rotation_matrix):
    """将旋转矩阵转换为四元数。

    输入:
    - `rotation_matrix`: `(3, 3)` 旋转矩阵。

    输出:
    - `numpy.ndarray` 形式的 `(w, x, y, z)` 四元数。
    """

    rot = np.asarray(rotation_matrix, dtype=np.float64)
    if rot.shape != (3, 3):
        raise ValueError("rotation_matrix must have shape (3, 3).")

    trace = float(np.trace(rot))
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (rot[2, 1] - rot[1, 2]) * s
        qy = (rot[0, 2] - rot[2, 0]) * s
        qz = (rot[1, 0] - rot[0, 1]) * s
    else:
        if rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
            s = 2.0 * np.sqrt(max(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2], 1e-12))
            qw = (rot[2, 1] - rot[1, 2]) / s
            qx = 0.25 * s
            qy = (rot[0, 1] + rot[1, 0]) / s
            qz = (rot[0, 2] + rot[2, 0]) / s
        elif rot[1, 1] > rot[2, 2]:
            s = 2.0 * np.sqrt(max(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2], 1e-12))
            qw = (rot[0, 2] - rot[2, 0]) / s
            qx = (rot[0, 1] + rot[1, 0]) / s
            qy = 0.25 * s
            qz = (rot[1, 2] + rot[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(max(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1], 1e-12))
            qw = (rot[1, 0] - rot[0, 1]) / s
            qx = (rot[0, 2] + rot[2, 0]) / s
            qy = (rot[1, 2] + rot[2, 1]) / s
            qz = 0.25 * s

    quat = np.array([qw, qx, qy, qz], dtype=np.float64)
    quat_norm = np.linalg.norm(quat)
    if quat_norm <= 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return quat / quat_norm


def _vector_field_names(prefix, size):
    return [f"{prefix}_{idx}" for idx in range(1, size + 1)]


def _flatten_vector(prefix, values):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return {name: float(value) for name, value in zip(_vector_field_names(prefix, arr.size), arr)}


def _float_or_nan(value):
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


class GraspRunCSVLogger:
    """抓取流程 CSV 日志记录器。

    输入:
    - 结果目录、运行标签和关节维度。

    输出:
    - 统一管理 outer loop 与 inner loop CSV 写入的日志对象。
    """

    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.run_dir = self.base_dir / timestamp
        self.run_dir.mkdir(parents=True, exist_ok=False)

        self.outer_path = self.run_dir / "outer_loop.csv"
        self.inner_path = self.run_dir / "inner_loop.csv"

        self._outer_file = self.outer_path.open("w", newline="", encoding="utf-8")
        self._inner_file = self.inner_path.open("w", newline="", encoding="utf-8")

        outer_headers = [
            "sim_time",
            "outer_step",
            "phase",
            "mode",
            "replan_flag",
        ]
        outer_headers += _vector_field_names("q_cmd", 7)
        outer_headers += _vector_field_names("dq_cmd", 7)
        outer_headers += _vector_field_names("q_actual", 7)
        outer_headers += _vector_field_names("dq_actual", 7)
        outer_headers += ["tcp_x", "tcp_y", "tcp_z", "tcp_qw", "tcp_qx", "tcp_qy", "tcp_qz"]
        outer_headers += ["target_x", "target_y", "target_z", "target_qw", "target_qx", "target_qy", "target_qz"]
        outer_headers += [
            "pos_err",
            "ori_err_deg",
            "tracking_cost",
            "action_smooth_cost",
            "collision_safety_cost",
            "total_cost",
        ]

        inner_headers = [
            "sim_time",
            "outer_step",
            "inner_step",
            "phase",
        ]
        inner_headers += _vector_field_names("q_ref", 7)
        inner_headers += _vector_field_names("dq_ref", 7)
        inner_headers += _vector_field_names("q_actual", 7)
        inner_headers += _vector_field_names("dq_actual", 7)
        inner_headers += _vector_field_names("q_err", 7)
        inner_headers += _vector_field_names("dq_err", 7)
        inner_headers += _vector_field_names("tau_cmd", 7)

        self._outer_writer = csv.DictWriter(self._outer_file, fieldnames=outer_headers)
        self._inner_writer = csv.DictWriter(self._inner_file, fieldnames=inner_headers)
        self._outer_writer.writeheader()
        self._inner_writer.writeheader()

    def log_outer(
        self,
        sim_time,
        outer_step,
        phase,
        mode,
        replan_flag,
        q_cmd,
        dq_cmd,
        q_actual,
        dq_actual,
        tcp_pos,
        tcp_quat,
        target_pos,
        target_quat,
        pos_err,
        ori_err_deg,
        tracking_cost,
        action_smooth_cost,
        collision_safety_cost,
        total_cost,
    ):
        row = {
            "sim_time": _float_or_nan(sim_time),
            "outer_step": int(outer_step),
            "phase": str(phase),
            "mode": str(mode),
            "replan_flag": int(bool(replan_flag)),
            "tcp_x": _float_or_nan(np.asarray(tcp_pos).reshape(-1)[0]),
            "tcp_y": _float_or_nan(np.asarray(tcp_pos).reshape(-1)[1]),
            "tcp_z": _float_or_nan(np.asarray(tcp_pos).reshape(-1)[2]),
            "tcp_qw": _float_or_nan(np.asarray(tcp_quat).reshape(-1)[0]),
            "tcp_qx": _float_or_nan(np.asarray(tcp_quat).reshape(-1)[1]),
            "tcp_qy": _float_or_nan(np.asarray(tcp_quat).reshape(-1)[2]),
            "tcp_qz": _float_or_nan(np.asarray(tcp_quat).reshape(-1)[3]),
            "target_x": _float_or_nan(np.asarray(target_pos).reshape(-1)[0]),
            "target_y": _float_or_nan(np.asarray(target_pos).reshape(-1)[1]),
            "target_z": _float_or_nan(np.asarray(target_pos).reshape(-1)[2]),
            "target_qw": _float_or_nan(np.asarray(target_quat).reshape(-1)[0]),
            "target_qx": _float_or_nan(np.asarray(target_quat).reshape(-1)[1]),
            "target_qy": _float_or_nan(np.asarray(target_quat).reshape(-1)[2]),
            "target_qz": _float_or_nan(np.asarray(target_quat).reshape(-1)[3]),
            "pos_err": _float_or_nan(pos_err),
            "ori_err_deg": _float_or_nan(ori_err_deg),
            "tracking_cost": _float_or_nan(tracking_cost),
            "action_smooth_cost": _float_or_nan(action_smooth_cost),
            "collision_safety_cost": _float_or_nan(collision_safety_cost),
            "total_cost": _float_or_nan(total_cost),
        }
        row.update(_flatten_vector("q_cmd", q_cmd))
        row.update(_flatten_vector("dq_cmd", dq_cmd))
        row.update(_flatten_vector("q_actual", q_actual))
        row.update(_flatten_vector("dq_actual", dq_actual))
        self._outer_writer.writerow(row)
        self._outer_file.flush()

    def log_inner(
        self,
        sim_time,
        outer_step,
        inner_step,
        phase,
        q_ref,
        dq_ref,
        q_actual,
        dq_actual,
        q_err,
        dq_err,
        tau_cmd,
    ):
        row = {
            "sim_time": _float_or_nan(sim_time),
            "outer_step": int(outer_step),
            "inner_step": int(inner_step),
            "phase": str(phase),
        }
        row.update(_flatten_vector("q_ref", q_ref))
        row.update(_flatten_vector("dq_ref", dq_ref))
        row.update(_flatten_vector("q_actual", q_actual))
        row.update(_flatten_vector("dq_actual", dq_actual))
        row.update(_flatten_vector("q_err", q_err))
        row.update(_flatten_vector("dq_err", dq_err))
        row.update(_flatten_vector("tau_cmd", tau_cmd))
        self._inner_writer.writerow(row)
        self._inner_file.flush()

    def close(self):
        self._outer_file.close()
        self._inner_file.close()

from __future__ import annotations

"""抓取过程中的运动基元。

运动基元只负责生成下一步运动目标，不直接驱动 MuJoCo 或控制器。
"""

import numpy as np

from openarm_control.grasp.types import MotionLimits
from openarm_control.grasp.utils import build_cartesian_step_target


def _matrix_to_quat_wxyz(matrix: np.ndarray) -> np.ndarray:
    """把 3x3 旋转矩阵转成 wxyz 顺序四元数。"""
    m = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    else:
        diag = np.diag(m)
        idx = int(np.argmax(diag))
        if idx == 0:
            s = np.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-12)) * 2.0
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif idx == 1:
            s = np.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-12)) * 2.0
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = np.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-12)) * 2.0
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
    quat = np.asarray([w, x, y, z], dtype=np.float64)
    return quat / max(float(np.linalg.norm(quat)), 1e-12)


def _quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    """把 wxyz 顺序四元数转成 3x3 旋转矩阵。"""
    w, x, y, z = (float(v) for v in np.asarray(quat, dtype=np.float64).reshape(4))
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    return np.asarray(
        [
            [ww + xx - yy - zz, 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), ww - xx + yy - zz, 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), ww - xx - yy + zz],
        ],
        dtype=np.float32,
    )


def _slerp_quat_wxyz(q_start: np.ndarray, q_end: np.ndarray, alpha: float) -> np.ndarray:
    """对四元数做球面线性插值，保证路径姿态连续平滑。"""
    q0 = np.asarray(q_start, dtype=np.float64).reshape(4)
    q1 = np.asarray(q_end, dtype=np.float64).reshape(4)
    q0 = q0 / max(float(np.linalg.norm(q0)), 1e-12)
    q1 = q1 / max(float(np.linalg.norm(q1)), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        quat = q0 + float(alpha) * (q1 - q0)
        return quat / max(float(np.linalg.norm(quat)), 1e-12)
    theta_0 = float(np.arccos(dot))
    sin_theta_0 = float(np.sin(theta_0))
    if sin_theta_0 <= 1e-12:
        return q0.copy()
    theta = theta_0 * float(alpha)
    s0 = float(np.sin(theta_0 - theta)) / sin_theta_0
    s1 = float(np.sin(theta)) / sin_theta_0
    quat = s0 * q0 + s1 * q1
    return quat / max(float(np.linalg.norm(quat)), 1e-12)


def interpolate_cartesian_transform(start_transform: np.ndarray, final_transform: np.ndarray, alpha: float) -> np.ndarray:
    """在 SE(3) 中按 alpha 插值位姿，同时插值位置和姿态。"""
    start_transform = np.asarray(start_transform, dtype=np.float32)
    final_transform = np.asarray(final_transform, dtype=np.float32)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    start_pos = start_transform[:3, 3]
    final_pos = final_transform[:3, 3]
    start_quat = _matrix_to_quat_wxyz(start_transform[:3, :3])
    final_quat = _matrix_to_quat_wxyz(final_transform[:3, :3])
    transform = final_transform.copy()
    transform[:3, 3] = start_pos * (1.0 - alpha) + final_pos * alpha
    transform[:3, :3] = _quat_wxyz_to_matrix(_slerp_quat_wxyz(start_quat, final_quat, alpha))
    return transform


def bspline_resample_cartesian_positions(positions: np.ndarray, sample_count: int) -> np.ndarray | None:
    """对路径点做可选 B 样条平滑。"""
    positions = np.asarray(positions, dtype=np.float32)
    if positions.ndim != 2 or positions.shape[0] < 4 or positions.shape[1] != 3:
        return None
    try:
        from scipy.interpolate import splprep, splev
    except Exception:
        return None

    sample_count = max(int(sample_count), int(positions.shape[0]))
    try:
        tck, _ = splprep([positions[:, 0], positions[:, 1], positions[:, 2]], s=0.0, k=min(3, positions.shape[0] - 1))
        u_new = np.linspace(0.0, 1.0, sample_count, dtype=np.float32)
        smooth = np.asarray(splev(u_new, tck), dtype=np.float32).T
        smooth[0] = positions[0]
        smooth[-1] = positions[-1]
        return smooth
    except Exception:
        return None


def build_limited_cartesian_step_target(
    start_transform,
    final_transform,
    step_index: int,
    cartesian_step_m: float,
    limits: MotionLimits | None = None,
    command_dt: float | None = None,
):
    """构造带 TCP 速度上限的笛卡尔小目标。

    cartesian_step_m 是阶段给定的固定步长；如果传入 MotionLimits 和 command_dt，
    则按 max_tcp_speed_mps * command_dt 进一步收紧单步位移。
    """
    effective_step_m = float(cartesian_step_m)
    if limits is not None and command_dt is not None:
        speed_limited_step = max(0.0, float(limits.max_tcp_speed_mps) * float(command_dt))
        if speed_limited_step > 0.0:
            effective_step_m = min(effective_step_m, speed_limited_step)
    return build_cartesian_step_target(
        start_transform=start_transform,
        final_transform=final_transform,
        step_index=step_index,
        cartesian_step_m=effective_step_m,
    )


def build_cartesian_waypoint_path(
    start_transform,
    final_transform,
    waypoint_spacing_m: float,
    via_positions=(),
    orientation_progress_exponent: float = 1.0,
):
    """Build TCP waypoint transforms along a piecewise-linear Cartesian path.

    The start pose itself is not returned. Returned waypoints interpolate both
    position and orientation, so the TCP path is geometrically smooth in SE(3).
    """
    start_transform = np.asarray(start_transform, dtype=np.float32)
    final_transform = np.asarray(final_transform, dtype=np.float32)
    start_pos = start_transform[:3, 3].astype(np.float32)
    final_pos = final_transform[:3, 3].astype(np.float32)
    start_quat = _matrix_to_quat_wxyz(start_transform[:3, :3])
    final_quat = _matrix_to_quat_wxyz(final_transform[:3, :3])
    points = [start_pos]
    points.extend(np.asarray(position, dtype=np.float32).reshape(3) for position in via_positions)
    points.append(final_pos)

    segment_lengths = [
        float(np.linalg.norm(points[idx + 1] - points[idx]))
        for idx in range(len(points) - 1)
    ]
    total_length = float(sum(segment_lengths))
    if total_length <= 1e-8:
        return [final_transform.copy()]

    # 路标平均间隔由 config.tcp_waypoint_spacing_m 传入；
    # 不再额外用“最大路标数”截断，否则会和固定分辨率目标冲突。
    spacing = max(float(waypoint_spacing_m), 1e-4)

    waypoints = []
    traversed_length = 0.0
    for start_pos_i, end_pos_i, segment_length in zip(points[:-1], points[1:], segment_lengths):
        if segment_length <= 1e-8:
            continue
        num_steps = max(1, int(np.ceil(segment_length / spacing)))
        for step_idx in range(1, num_steps + 1):
            alpha = float(step_idx) / float(num_steps)
            waypoint = final_transform.copy()
            waypoint[:3, 3] = start_pos_i * (1.0 - alpha) + end_pos_i * alpha
            global_alpha = min(1.0, max(0.0, (traversed_length + alpha * segment_length) / max(total_length, 1e-8)))
            ori_alpha = global_alpha ** max(float(orientation_progress_exponent), 1e-6)
            waypoint[:3, :3] = _quat_wxyz_to_matrix(_slerp_quat_wxyz(start_quat, final_quat, ori_alpha))
            if waypoints and np.linalg.norm(waypoint[:3, 3] - waypoints[-1][:3, 3]) <= 1e-5:
                continue
            waypoints.append(waypoint)
        traversed_length += segment_length
    if not waypoints:
        waypoints.append(final_transform.copy())
    else:
        waypoints[-1] = final_transform.copy()
    return waypoints

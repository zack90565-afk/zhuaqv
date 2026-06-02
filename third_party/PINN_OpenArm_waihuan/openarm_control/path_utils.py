"""关节路径处理工具。

输入:
- 关节路径、累计弧长和待投影的关节状态。

输出:
- 路径累计长度、路径插值结果和当前路径推进距离。
"""

from __future__ import annotations

import numpy as np


def build_joint_path_arc_lengths(path):
    """计算关节路径累计弧长。

    输入:
    - `(N, 7)` 关节路径。

    输出:
    - `(N,)` 累计弧长数组。
    """

    path = np.asarray(path, dtype=np.float32)
    if path.ndim != 2 or path.shape[1] != 7:
        raise ValueError("Joint path must have shape (N, 7).")
    if path.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    return np.concatenate(
        [np.zeros((1,), dtype=np.float32), np.cumsum(segment_lengths, dtype=np.float32)],
        axis=0,
    )


def sample_joint_path_at_distance(path, arc_lengths, distance):
    """按弧长采样关节路径。

    输入:
    - 关节路径、累计弧长和目标距离。

    输出:
    - 对应距离处的插值关节配置。
    """

    path = np.asarray(path, dtype=np.float32)
    arc_lengths = np.asarray(arc_lengths, dtype=np.float32)
    if path.shape[0] == 0:
        raise ValueError("Cannot sample an empty joint path.")
    if path.shape[0] == 1:
        return path[0].copy()

    distance = float(np.clip(distance, arc_lengths[0], arc_lengths[-1]))
    upper = int(np.searchsorted(arc_lengths, distance, side="right"))
    if upper <= 0:
        return path[0].copy()
    if upper >= path.shape[0]:
        return path[-1].copy()

    lower = upper - 1
    segment_length = float(arc_lengths[upper] - arc_lengths[lower])
    if segment_length <= 1e-8:
        return path[upper].copy()

    alpha = float((distance - arc_lengths[lower]) / segment_length)
    return ((1.0 - alpha) * path[lower] + alpha * path[upper]).astype(np.float32)


def project_joint_to_path_distance(path, arc_lengths, q_query, previous_distance=0.0):
    """将当前关节状态投影到路径进度上。

    输入:
    - 关节路径、累计弧长、当前关节和上一时刻进度。

    输出:
    - 当前最合理的路径推进距离。
    """

    path = np.asarray(path, dtype=np.float32)
    arc_lengths = np.asarray(arc_lengths, dtype=np.float32)
    q_query = np.asarray(q_query, dtype=np.float32)
    if path.shape[0] == 0:
        return 0.0
    if path.shape[0] == 1:
        return float(arc_lengths[0])

    best_distance = float(np.clip(previous_distance, arc_lengths[0], arc_lengths[-1]))
    best_error = np.inf
    for segment_idx in range(path.shape[0] - 1):
        q_start = path[segment_idx]
        q_end = path[segment_idx + 1]
        delta = q_end - q_start
        denom = float(np.dot(delta, delta))
        if denom <= 1e-10:
            alpha = 0.0
            q_proj = q_start
        else:
            alpha = float(np.clip(np.dot(q_query - q_start, delta) / denom, 0.0, 1.0))
            q_proj = q_start + alpha * delta

        error = float(np.linalg.norm(q_query - q_proj))
        if error < best_error:
            best_error = error
            best_distance = float(
                (1.0 - alpha) * arc_lengths[segment_idx]
                + alpha * arc_lengths[segment_idx + 1]
            )
    return max(best_distance, float(previous_distance))

"""关节轨迹插值模块。

输入:
- 离散的关节路径点、段持续时间和边界速度。

输出:
- 可按时间连续采样的关节位置与速度参考。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CubicJointTrajectorySegment:
    """单段三次关节轨迹。

    输入:
    - 段起终点关节状态、边界速度和持续时间。

    输出:
    - 可按时间采样的位置与速度曲线。
    """

    q_start: np.ndarray
    q_end: np.ndarray
    dq_start: np.ndarray
    dq_end: np.ndarray
    duration: float

    def __post_init__(self):
        self.q_start = np.asarray(self.q_start, dtype=np.float64)
        self.q_end = np.asarray(self.q_end, dtype=np.float64)
        self.dq_start = np.asarray(self.dq_start, dtype=np.float64)
        self.dq_end = np.asarray(self.dq_end, dtype=np.float64)
        self.duration = float(self.duration)
        if self.q_start.shape != self.q_end.shape or self.q_start.shape != self.dq_start.shape or self.q_start.shape != self.dq_end.shape:
            raise ValueError("All trajectory boundary arrays must share the same shape.")
        if self.duration <= 0.0:
            raise ValueError("Trajectory duration must be positive.")

    def sample(self, t):
        t = float(np.clip(t, 0.0, self.duration))
        s = t / self.duration
        s2 = s * s
        s3 = s2 * s

        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = s3 - 2.0 * s2 + s
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = s3 - s2

        q = (
            h00 * self.q_start
            + h10 * self.duration * self.dq_start
            + h01 * self.q_end
            + h11 * self.duration * self.dq_end
        )

        dh00 = (6.0 * s2 - 6.0 * s) / self.duration
        dh10 = 3.0 * s2 - 4.0 * s + 1.0
        dh01 = (-6.0 * s2 + 6.0 * s) / self.duration
        dh11 = 3.0 * s2 - 2.0 * s
        dq = dh00 * self.q_start + dh10 * self.dq_start + dh01 * self.q_end + dh11 * self.dq_end
        return q, dq


class JointCommandInterpolator:
    """多段关节轨迹插值器。

    输入:
    - 离散路径点和每段时长。

    输出:
    - 外环任意采样时刻对应的关节位置与速度参考。
    """

    def __init__(self, initial_q, initial_dq=None):
        self.current_q = np.asarray(initial_q, dtype=np.float64).copy()
        if initial_dq is None:
            self.current_dq = np.zeros_like(self.current_q, dtype=np.float64)
        else:
            self.current_dq = np.asarray(initial_dq, dtype=np.float64).copy()
        if self.current_q.shape != self.current_dq.shape:
            raise ValueError("initial_q and initial_dq must share the same shape.")

    def reset(self, q, dq=None):
        self.current_q = np.asarray(q, dtype=np.float64).copy()
        if dq is None:
            self.current_dq = np.zeros_like(self.current_q, dtype=np.float64)
        else:
            self.current_dq = np.asarray(dq, dtype=np.float64).copy()
        if self.current_q.shape != self.current_dq.shape:
            raise ValueError("q and dq must share the same shape.")

    def build_segment(self, next_q, next_dq, duration):
        next_q = np.asarray(next_q, dtype=np.float64)
        next_dq = np.asarray(next_dq, dtype=np.float64)
        if next_q.shape != self.current_q.shape or next_dq.shape != self.current_dq.shape:
            raise ValueError("next_q and next_dq must match the interpolator state shape.")

        segment = CubicJointTrajectorySegment(
            q_start=self.current_q,
            q_end=next_q,
            dq_start=self.current_dq,
            dq_end=next_dq,
            duration=duration,
        )
        self.current_q = next_q.copy()
        self.current_dq = next_dq.copy()
        return segment

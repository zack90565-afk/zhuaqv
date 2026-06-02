from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MotionLimits:
    """运动约束参数。

    max_tcp_* 描述笛卡尔空间约束，max_joint_step_rad 描述单次外层控制周期允许的关节变化。
    当前抓取流程主要使用固定笛卡尔步长；速度/加速度字段作为统一约束入口，便于后续收紧。
    """

    max_tcp_speed_mps: float = 0.03
    max_tcp_accel_mps2: float = 0.20
    max_tcp_angular_speed_radps: float = 0.50
    max_tcp_angular_accel_radps2: float = 2.0
    max_joint_step_rad: float = 0.055


@dataclass(frozen=True)
class GraspRunSpec:
    """一次抓取运行的约束集合。

    该结构把命令行参数、默认路径、控制目标 body 名称和执行参数统一固定下来。
    后续抓取预估、场景生成和执行层都只消费这里的确定结果，不再重复推断路径。
    """

    scene_dir: Path
    base_scene: Path
    tcp_pose_path: Path
    output_scene: Path
    checkpoint_dir: Path
    predictor_mode: str
    trajectory_dir: Path
    trajectory_path: Path | None
    pregrasp_offset_m: float
    tcp_pose_index: int
    visual_tcp_body_name: str
    visual_pregrasp_body_name: str
    tcp_control_body_name: str
    pregrasp_control_body_name: str
    tcp_axis_mapping: np.ndarray
    attach_body_after_grasp_name: str | None
    grasp_reference_body_name: str | None
    place_body_position: tuple[float, float, float] | None
    tcp_pose_in_object: np.ndarray | None
    pregrasp_pose_in_object: np.ndarray | None
    motion_limits: MotionLimits
    headless: bool
    record_trajectory: bool
    playback_fps: float
    print_every: int


@dataclass(frozen=True)
class GraspTargetSpec:
    """抓取预估结果：最终抓取和预抓取的可视化/控制位姿。"""

    tcp_pose: np.ndarray
    pregrasp_pose: np.ndarray
    tcp_control_pose: np.ndarray
    pregrasp_control_pose: np.ndarray
    tcp_pose_in_object: np.ndarray
    pregrasp_pose_in_object: np.ndarray


@dataclass(frozen=True)
class GraspExecutionResult:
    """抓取执行结果的轻量描述。"""

    converged: bool
    final_phase: str
    trajectory_path: Path | None
    final_pos_err: float
    final_ori_err_deg: float

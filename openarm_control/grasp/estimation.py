from __future__ import annotations

from pathlib import Path

import numpy as np

from openarm_control.scene_utils import get_body_transform, load_model_from_path
from openarm_control.grasp.types import GraspRunSpec, GraspTargetSpec


def validate_transform_4x4(pose: np.ndarray, source: str = "pose") -> np.ndarray:
    """校验齐次变换矩阵格式。"""
    pose = np.asarray(pose, dtype=np.float32)
    if pose.shape != (4, 4):
        raise ValueError(f"Expected {source} to contain a 4x4 transform, got {pose.shape}.")
    if not np.allclose(pose[3], np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32), atol=1e-5):
        raise ValueError(f"Expected last row of {source} to be [0, 0, 0, 1].")
    return pose


def load_grasp_pose(path: Path, pose_index: int = 0) -> np.ndarray:
    """读取单个抓取位姿，兼容 (4,4) 和 (N,4,4) 两种 npy 格式。"""
    pose = np.asarray(np.load(path), dtype=np.float32)
    if pose.ndim == 3 and pose.shape[1:] == (4, 4):
        if not 0 <= int(pose_index) < pose.shape[0]:
            raise IndexError(f"TCP pose index {pose_index} out of range for {path}; valid range is 0..{pose.shape[0] - 1}.")
        print(f"[抓取位姿] 使用 TCP 位姿索引 {int(pose_index)}，文件={path}，数组形状={pose.shape}。")
        pose = pose[int(pose_index)]
    return validate_transform_4x4(pose, source=str(path))


def apply_tcp_axis_mapping(pose: np.ndarray, rotation_mapping: np.ndarray) -> np.ndarray:
    """把视觉抓取坐标系转换为机器人控制 TCP 坐标系。"""
    pose = validate_transform_4x4(pose, source="tcp_pose").copy()
    rotation_mapping = np.asarray(rotation_mapping, dtype=np.float32)
    if rotation_mapping.shape != (3, 3):
        raise ValueError(f"Expected TCP axis mapping to be 3x3, got {rotation_mapping.shape}.")
    pose[:3, :3] = pose[:3, :3] @ rotation_mapping
    return pose


def build_pregrasp_pose(tcp_pose: np.ndarray, offset_m: float) -> np.ndarray:
    """沿最终抓取位姿蓝轴反方向后退，生成预抓取位姿。"""
    pose = validate_transform_4x4(tcp_pose, source="tcp_pose").copy()
    visual_blue_axis_in_world = pose[:3, 2]
    pose[:3, 3] = pose[:3, 3] - float(offset_m) * visual_blue_axis_in_world
    return pose


def pose_to_object_frame(world_pose: np.ndarray, object_pose: np.ndarray) -> np.ndarray:
    """把世界坐标系中的位姿转换到目标物体局部坐标系。"""
    return np.asarray(np.linalg.inv(object_pose) @ world_pose, dtype=np.float32)


def pose_from_object_frame(object_pose: np.ndarray, object_relative_pose: np.ndarray) -> np.ndarray:
    """把目标物体局部坐标系中的位姿恢复到世界坐标系。"""
    return np.asarray(object_pose @ object_relative_pose, dtype=np.float32)


def load_reference_body_pose(run_spec: GraspRunSpec) -> np.ndarray | None:
    """读取初始场景中参考物体的位姿。"""
    body_name = run_spec.grasp_reference_body_name
    if not body_name:
        return None
    model = load_model_from_path(run_spec.base_scene)
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return get_body_transform(model, data, body_name)


def estimate_grasp_target(run_spec: GraspRunSpec) -> GraspTargetSpec:
    """根据运行约束生成最终抓取和预抓取的可视化/控制位姿。"""
    tcp_pose = load_grasp_pose(run_spec.tcp_pose_path, pose_index=run_spec.tcp_pose_index)
    pregrasp_pose = build_pregrasp_pose(tcp_pose, run_spec.pregrasp_offset_m)
    tcp_control_pose = apply_tcp_axis_mapping(tcp_pose, run_spec.tcp_axis_mapping)
    pregrasp_control_pose = apply_tcp_axis_mapping(pregrasp_pose, run_spec.tcp_axis_mapping)
    reference_body_pose = load_reference_body_pose(run_spec)
    if reference_body_pose is None:
        tcp_pose_in_object = tcp_control_pose.copy()
        pregrasp_pose_in_object = pregrasp_control_pose.copy()
    else:
        tcp_pose_in_object = pose_to_object_frame(tcp_control_pose, reference_body_pose)
        pregrasp_pose_in_object = pose_to_object_frame(pregrasp_control_pose, reference_body_pose)
    return GraspTargetSpec(
        tcp_pose=tcp_pose,
        pregrasp_pose=pregrasp_pose,
        tcp_control_pose=tcp_control_pose,
        pregrasp_control_pose=pregrasp_control_pose,
        tcp_pose_in_object=tcp_pose_in_object,
        pregrasp_pose_in_object=pregrasp_pose_in_object,
    )

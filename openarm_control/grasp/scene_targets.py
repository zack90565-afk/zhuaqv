from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from openarm_control.grasp.types import GraspRunSpec, GraspTargetSpec
from openarm_control.scene_utils import get_body_transform, load_model_from_path
from openarm_control.grasp.xml_utils import (
    add_pose_body,
    fmt,
    remove_existing_visualizations,
    rewrite_asset_paths_relative_to_output,
    rotation_matrix_to_quat_wxyz,
)


PLACE_TARGET_TRANSLATION_FROM_GRASP = (0.20, 0.17, 0.006)
PREPLACE_EXTRA_TRANSLATION_FROM_PLACE = (0.0, 0.0, 0.10)
VISUAL_PREPLACE_TARGET_BODY_NAME = "preplace_target_pose"
VISUAL_PLACE_TARGET_BODY_NAME = "place_target_pose"
VISUAL_PLACE_BODY_TARGET_NAME = "place_body_target_pose"


def _pose_to_position_quaternion(pose):
    position = tuple(float(value) for value in pose[:3, 3])
    rotation_rows = tuple(tuple(float(value) for value in row) for row in pose[:3, :3])
    quaternion = rotation_matrix_to_quat_wxyz([list(row) for row in rotation_rows])
    return position, quaternion


def _get_initial_body_transform(run_spec: GraspRunSpec) -> np.ndarray | None:
    body_name = run_spec.grasp_reference_body_name
    if body_name is None:
        return None
    try:
        import mujoco

        model = load_model_from_path(run_spec.base_scene)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return get_body_transform(model, data, body_name)
    except Exception as exc:
        print(f"[场景生成] 警告：无法读取放置参考物体 {body_name} 的初始位姿：{exc}")
        return None


def patch_left_gripper_position_actuators(root: ET.Element) -> bool:
    """把左手夹爪执行器改为位置控制，便于按开口宽度张开或闭合。"""
    actuator = root.find("actuator")
    if actuator is None:
        return False
    patched = False
    for child in actuator:
        if child.get("name") in {"left_finger1_ctrl", "left_finger2_ctrl"}:
            child.tag = "position"
            patched = True
    return patched


def patch_included_left_gripper_actuators(root: ET.Element, base_scene, output_scene) -> bool:
    """Patch included robot XMLs without modifying the original bundle files."""
    patched_any = False
    base_scene = Path(base_scene)
    output_scene = Path(output_scene)
    for include in root.findall("include"):
        include_file = include.get("file")
        if not include_file:
            continue
        include_path = Path(include_file)
        include_source = include_path if include_path.is_absolute() else base_scene.parent / include_path
        include_source = include_source.resolve()
        if not include_source.is_file():
            continue

        include_tree = ET.parse(include_source)
        include_root = include_tree.getroot()
        if not patch_left_gripper_position_actuators(include_root):
            continue

        include_output = output_scene.parent / f"{output_scene.stem}_{include_source.name}"
        rewrite_asset_paths_relative_to_output(include_root, include_source, include_output)
        ET.indent(include_tree, space="  ")
        include_tree.write(include_output, encoding="utf-8", xml_declaration=True)
        include.set("file", str(Path(os.path.relpath(include_output, output_scene.parent))))
        patched_any = True
    return patched_any


def add_empty_pose_body(
    worldbody: ET.Element,
    body_name: str,
    position: tuple[float, float, float],
    quaternion: tuple[float, float, float, float],
) -> None:
    """添加一个无可视化几何的目标 body，供控制器读取目标位姿。"""
    ET.SubElement(
        worldbody,
        "body",
        name=body_name,
        pos=fmt(position),
        quat=fmt(quaternion),
    )


def _add_place_target_visualizations(
    worldbody: ET.Element,
    run_spec: GraspRunSpec,
    target_spec: GraspTargetSpec,
) -> None:
    """添加预放置/放置 TCP 目标可视化 body。

    这里只用于静态场景查看。放置/预放置位姿写死为抓取位姿的世界坐标平移，
    姿态直接沿用抓取 TCP 姿态，不再根据物体附着关系反算。
    """
    initial_body_transform = _get_initial_body_transform(run_spec)
    if run_spec.place_body_position is not None and initial_body_transform is not None:
        place_body_transform = np.asarray(initial_body_transform, dtype=np.float32).copy()
        place_body_transform[:3, 3] = np.asarray(run_spec.place_body_position, dtype=np.float32)
        preplace_body_transform = place_body_transform.copy()
        preplace_body_transform[2, 3] += 0.10
        body_to_tcp = np.linalg.inv(np.asarray(initial_body_transform, dtype=np.float64)) @ np.asarray(
            target_spec.tcp_pose,
            dtype=np.float64,
        )
        place_tcp_transform = (np.asarray(place_body_transform, dtype=np.float64) @ body_to_tcp).astype(np.float32)
        preplace_tcp_transform = (np.asarray(preplace_body_transform, dtype=np.float64) @ body_to_tcp).astype(np.float32)
        place_body_position, place_body_quaternion = _pose_to_position_quaternion(place_body_transform)
        add_pose_body(
            worldbody=worldbody,
            body_name=VISUAL_PLACE_BODY_TARGET_NAME,
            position=place_body_position,
            quaternion=place_body_quaternion,
            axis_length=0.08,
            axis_radius=0.0035,
            origin_radius=0.010,
            group=0,
        )
        print(
            f"[场景生成] 目标物体放置位姿 {VISUAL_PLACE_BODY_TARGET_NAME}："
            f"位置={fmt(place_body_position)}，四元数(wxyz)={fmt(place_body_quaternion)}"
        )
    else:
        place_tcp_transform = target_spec.tcp_pose.copy()
        for index, offset in enumerate(PLACE_TARGET_TRANSLATION_FROM_GRASP):
            place_tcp_transform[index, 3] += float(offset)
        preplace_tcp_transform = place_tcp_transform.copy()
        for index, offset in enumerate(PREPLACE_EXTRA_TRANSLATION_FROM_PLACE):
            preplace_tcp_transform[index, 3] += float(offset)
    preplace_position, preplace_quaternion = _pose_to_position_quaternion(preplace_tcp_transform)
    place_position, place_quaternion = _pose_to_position_quaternion(place_tcp_transform)

    add_pose_body(
        worldbody=worldbody,
        body_name=VISUAL_PREPLACE_TARGET_BODY_NAME,
        position=preplace_position,
        quaternion=preplace_quaternion,
        axis_length=0.10,
        axis_radius=0.0045,
        origin_radius=0.009,
        group=0,
    )
    add_pose_body(
        worldbody=worldbody,
        body_name=VISUAL_PLACE_TARGET_BODY_NAME,
        position=place_position,
        quaternion=place_quaternion,
        axis_length=0.10,
        axis_radius=0.0045,
        origin_radius=0.009,
        group=0,
    )
    print(
        f"[场景生成] 预放置 TCP 可视化 {VISUAL_PREPLACE_TARGET_BODY_NAME}："
        f"位置={fmt(preplace_position)}，四元数(wxyz)={fmt(preplace_quaternion)}"
    )
    print(
        f"[场景生成] 放置 TCP 可视化 {VISUAL_PLACE_TARGET_BODY_NAME}："
        f"位置={fmt(place_position)}，四元数(wxyz)={fmt(place_quaternion)}"
    )


def generate_target_scene(run_spec: GraspRunSpec, target_spec: GraspTargetSpec):
    """根据抓取目标生成带可视化/控制 target body 的 MuJoCo 场景。"""
    tcp_position, tcp_quaternion = _pose_to_position_quaternion(target_spec.tcp_pose)
    pregrasp_position, pregrasp_quaternion = _pose_to_position_quaternion(target_spec.pregrasp_pose)
    control_tcp_position, control_tcp_quaternion = _pose_to_position_quaternion(target_spec.tcp_control_pose)
    control_pregrasp_position, control_pregrasp_quaternion = _pose_to_position_quaternion(target_spec.pregrasp_control_pose)

    tree = ET.parse(run_spec.base_scene)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"worldbody not found in {run_spec.base_scene}.")

    run_spec.output_scene.parent.mkdir(parents=True, exist_ok=True)
    remove_existing_visualizations(worldbody)
    if not patch_left_gripper_position_actuators(root):
        if not patch_included_left_gripper_actuators(root, run_spec.base_scene, run_spec.output_scene):
            raise ValueError("MuJoCo XML is missing left gripper actuators.")

    add_pose_body(
        worldbody=worldbody,
        body_name=run_spec.visual_tcp_body_name,
        position=tcp_position,
        quaternion=tcp_quaternion,
        axis_length=0.08,
        axis_radius=0.004,
        origin_radius=0.008,
        group=0,
    )
    add_pose_body(
        worldbody=worldbody,
        body_name=run_spec.visual_pregrasp_body_name,
        position=pregrasp_position,
        quaternion=pregrasp_quaternion,
        axis_length=0.08,
        axis_radius=0.004,
        origin_radius=0.008,
        group=0,
    )
    add_empty_pose_body(
        worldbody=worldbody,
        body_name=run_spec.tcp_control_body_name,
        position=control_tcp_position,
        quaternion=control_tcp_quaternion,
    )
    add_empty_pose_body(
        worldbody=worldbody,
        body_name=run_spec.pregrasp_control_body_name,
        position=control_pregrasp_position,
        quaternion=control_pregrasp_quaternion,
    )
    _add_place_target_visualizations(worldbody, run_spec, target_spec)

    rewrite_asset_paths_relative_to_output(root, run_spec.base_scene, run_spec.output_scene)

    ET.indent(tree, space="  ")
    tree.write(run_spec.output_scene, encoding="utf-8", xml_declaration=True)

    print(f"[场景生成] 已写入带 TCP 目标体的 MuJoCo 场景：{run_spec.output_scene}")
    print(f"[场景生成] 抓取目标位姿 tcp_target_pose：位置={fmt(tcp_position)}，四元数(wxyz)={fmt(tcp_quaternion)}")
    print(
        f"[场景生成] 预抓取位姿 pregrasp_target_pose：沿视觉蓝轴反方向后退={run_spec.pregrasp_offset_m:.6f}m，"
        f"位置={fmt(pregrasp_position)}，四元数(wxyz)={fmt(pregrasp_quaternion)}"
    )
    print(
        "[场景生成] 控制目标位姿 control_target_pose：位置与可视化目标相同，隐藏 body 使用 openarm_left_hand_tcp 坐标系，"
        f"四元数(wxyz)={fmt(control_tcp_quaternion)}"
    )
    return run_spec.output_scene

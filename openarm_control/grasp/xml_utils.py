from __future__ import annotations

"""抓取场景 XML 生成工具。

这里放新抓取管线真正需要的 XML 小函数，避免运行时依赖旧的离线 M2T2 场景脚本。
"""

import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path


VISUALIZATION_BODY_NAME_RE = re.compile(
    r"(obj\d+_center_pose|tcp_target_pose|pregrasp_target_pose|preplace_target_pose|place_target_pose|place_body_target_pose)"
)


def fmt(values: list[float] | tuple[float, ...] | float) -> str:
    """把数值或数值序列格式化成 MuJoCo XML 属性字符串。"""
    if isinstance(values, (list, tuple)):
        return " ".join(f"{value:.9g}" for value in values)
    return f"{values:.9g}"


def normalize_quaternion(quat: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """归一化 wxyz 四元数。"""
    norm = math.sqrt(sum(component * component for component in quat))
    if norm == 0.0:
        raise ValueError("Encountered zero-norm quaternion.")
    return tuple(component / norm for component in quat)


def rotation_matrix_to_quat_wxyz(matrix: list[list[float]]) -> tuple[float, float, float, float]:
    """把 3x3 旋转矩阵转换为 MuJoCo 使用的 wxyz 四元数。"""
    m00, m01, m02 = matrix[0]
    m10, m11, m12 = matrix[1]
    m20, m21, m22 = matrix[2]
    trace = m00 + m11 + m22

    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        quat = (
            0.25 * s,
            (m21 - m12) / s,
            (m02 - m20) / s,
            (m10 - m01) / s,
        )
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        quat = (
            (m21 - m12) / s,
            0.25 * s,
            (m01 + m10) / s,
            (m02 + m20) / s,
        )
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        quat = (
            (m02 - m20) / s,
            (m01 + m10) / s,
            0.25 * s,
            (m12 + m21) / s,
        )
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        quat = (
            (m10 - m01) / s,
            (m02 + m20) / s,
            (m12 + m21) / s,
            0.25 * s,
        )
    return normalize_quaternion(quat)


def rewrite_asset_paths_relative_to_output(root: ET.Element, base_scene: Path, output: Path) -> None:
    """当输出 XML 不在原场景目录时，重写 asset/file 为相对输出路径。"""
    if output.parent == base_scene.parent:
        return

    asset = root.find("asset")
    if asset is None:
        return

    compiler = root.find("compiler")
    meshdir = Path(compiler.get("meshdir", "")) if compiler is not None else Path("")

    def candidate_paths(file_path: Path):
        yield (base_scene.parent / file_path).resolve()
        if str(meshdir):
            yield (base_scene.parent / meshdir / file_path).resolve()

        stripped_parts = [part for part in file_path.parts if part not in ("..", ".")]
        if not stripped_parts:
            return
        stripped_path = Path(*stripped_parts)
        cursor = base_scene.parent
        for _ in range(6):
            yield (cursor / stripped_path).resolve()
            if str(meshdir):
                yield (cursor / meshdir / stripped_path).resolve()
            if cursor.parent == cursor:
                break
            cursor = cursor.parent

    for element in asset.iter():
        file_attr = element.get("file")
        if not file_attr:
            continue
        file_path = Path(file_attr)
        if file_path.is_absolute():
            asset_abs_path = file_path.resolve()
        else:
            asset_abs_path = next(
                (candidate for candidate in candidate_paths(file_path) if candidate.exists()),
                (base_scene.parent / file_path).resolve(),
            )
        element.set("file", str(asset_abs_path))


def remove_existing_visualizations(worldbody: ET.Element) -> None:
    """删除旧 target/body 可视化，避免重复生成同名 body。"""
    to_remove = []
    for child in worldbody.findall("body"):
        name = child.get("name", "")
        if VISUALIZATION_BODY_NAME_RE.fullmatch(name):
            to_remove.append(child)
    for child in to_remove:
        worldbody.remove(child)


def add_pose_body(
    worldbody: ET.Element,
    body_name: str,
    position: tuple[float, float, float],
    quaternion: tuple[float, float, float, float],
    axis_length: float,
    axis_radius: float,
    origin_radius: float,
    group: int,
) -> None:
    """添加带红/绿/蓝坐标轴的 target body。"""
    common = {
        "contype": "0",
        "conaffinity": "0",
        "group": str(group),
    }

    body = ET.SubElement(
        worldbody,
        "body",
        name=body_name,
        pos=fmt(position),
        quat=fmt(quaternion),
    )
    ET.SubElement(
        body,
        "geom",
        name=f"{body_name}_origin",
        type="sphere",
        size=fmt(origin_radius),
        rgba="1 0.85 0.2 0.95",
        **common,
    )
    ET.SubElement(
        body,
        "geom",
        name=f"{body_name}_x_axis",
        type="capsule",
        fromto=fmt((0.0, 0.0, 0.0, axis_length, 0.0, 0.0)),
        size=fmt(axis_radius),
        rgba="1 0 0 0.95",
        **common,
    )
    ET.SubElement(
        body,
        "geom",
        name=f"{body_name}_y_axis",
        type="capsule",
        fromto=fmt((0.0, 0.0, 0.0, 0.0, axis_length, 0.0)),
        size=fmt(axis_radius),
        rgba="0 1 0 0.95",
        **common,
    )
    ET.SubElement(
        body,
        "geom",
        name=f"{body_name}_z_axis",
        type="capsule",
        fromto=fmt((0.0, 0.0, 0.0, 0.0, 0.0, axis_length)),
        size=fmt(axis_radius),
        rgba="0.15 0.45 1 0.95",
        **common,
    )

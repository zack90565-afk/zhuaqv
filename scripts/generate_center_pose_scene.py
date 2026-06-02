#!/usr/bin/env python3
"""Generate a MuJoCo scene with M2T2 object-center pose visualizations."""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


DEFAULT_BASE_SCENE = Path("scenes/bundles/ramekin_base/openarm_tabletop_ramekin_scene.xml")
DEFAULT_POSE_DIR = Path(
    "datasets/m2t2_ramekin_scaled70"
)

VISUALIZATION_BODY_NAME_RE = re.compile(r"(obj\d+_center_pose|tcp_target_pose|pregrasp_target_pose)")


@dataclass(frozen=True)
class PoseSelection:
    object_id: int
    grasp_id: int
    confidence: float
    position: tuple[float, float, float]
    rotation: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    quaternion: tuple[float, float, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read M2T2 object center-pose CSV files, pick the highest-confidence pose "
            "for each object, and inject pose-axis visualizations into a MuJoCo XML scene."
        )
    )
    parser.add_argument(
        "--base-scene",
        type=Path,
        default=DEFAULT_BASE_SCENE,
        help="Base MuJoCo XML scene to augment.",
    )
    parser.add_argument(
        "--pose-dir",
        type=Path,
        default=DEFAULT_POSE_DIR,
        help="Directory containing object_*_center_poses.csv files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output MuJoCo XML path. Defaults to <base-scene-stem>_tcp_targets.xml.",
    )
    parser.add_argument(
        "--tcp-object-id",
        type=int,
        default=0,
        help="Object id whose best center pose is used as the TCP target.",
    )
    parser.add_argument(
        "--pregrasp-offset",
        type=float,
        default=0.05,
        help="Pregrasp retreat distance in meters along the object's local -Z axis.",
    )
    parser.add_argument(
        "--visualization-mode",
        choices=("targets_only",),
        default="targets_only",
        help="Visualization layout. targets_only shows tcp_target_pose and pregrasp_target_pose only.",
    )
    parser.add_argument(
        "--axis-length",
        type=float,
        default=0.08,
        help="Axis visualization length in meters.",
    )
    parser.add_argument(
        "--axis-radius",
        type=float,
        default=0.004,
        help="Axis capsule radius in meters.",
    )
    parser.add_argument(
        "--origin-radius",
        type=float,
        default=0.008,
        help="Origin sphere radius in meters.",
    )
    parser.add_argument(
        "--group",
        type=int,
        default=0,
        help="MuJoCo geom group id used for the visualization geoms.",
    )
    return parser.parse_args()


def fmt(values: list[float] | tuple[float, ...] | float) -> str:
    if isinstance(values, (list, tuple)):
        return " ".join(f"{value:.9g}" for value in values)
    return f"{values:.9g}"


def normalize_quaternion(quat: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    norm = math.sqrt(sum(component * component for component in quat))
    if norm == 0.0:
        raise ValueError("Encountered zero-norm quaternion.")
    return tuple(component / norm for component in quat)


def rotation_matrix_to_quat_wxyz(matrix: list[list[float]]) -> tuple[float, float, float, float]:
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


def read_best_pose(csv_path: Path) -> PoseSelection:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        best_row: dict[str, str] | None = None
        best_confidence = float("-inf")
        for row in reader:
            confidence = float(row["confidence"])
            if confidence > best_confidence:
                best_confidence = confidence
                best_row = row

    if best_row is None:
        raise ValueError(f"No pose rows found in {csv_path}")

    matrix = [
        [float(best_row[f"center_pose_T{row}{col}"]) for col in range(4)]
        for row in range(4)
    ]
    rotation_rows = (
        (matrix[0][0], matrix[0][1], matrix[0][2]),
        (matrix[1][0], matrix[1][1], matrix[1][2]),
        (matrix[2][0], matrix[2][1], matrix[2][2]),
    )
    position = (matrix[0][3], matrix[1][3], matrix[2][3])
    quaternion = rotation_matrix_to_quat_wxyz([list(row) for row in rotation_rows])
    object_id = int(best_row["object_id"])

    return PoseSelection(
        object_id=object_id,
        grasp_id=int(best_row["grasp_id"]),
        confidence=best_confidence,
        position=position,
        rotation=rotation_rows,
        quaternion=quaternion,
    )


def rewrite_asset_paths_relative_to_output(root: ET.Element, base_scene: Path, output: Path) -> None:
    if output.parent == base_scene.parent:
        return

    asset = root.find("asset")
    if asset is None:
        return

    for element in asset.iter():
        file_attr = element.get("file")
        if not file_attr:
            continue
        asset_abs_path = (base_scene.parent / file_attr).resolve()
        element.set("file", str(Path(os.path.relpath(asset_abs_path, output.parent))))


def remove_existing_visualizations(worldbody: ET.Element) -> None:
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


def compute_pregrasp_position(
    pose: PoseSelection,
    pregrasp_offset: float,
) -> tuple[float, float, float]:
    local_z_in_world = (
        pose.rotation[0][2],
        pose.rotation[1][2],
        pose.rotation[2][2],
    )
    return tuple(
        pose.position[index] - pregrasp_offset * local_z_in_world[index]
        for index in range(3)
    )


def main() -> None:
    args = parse_args()
    base_scene = args.base_scene.resolve()
    pose_dir = args.pose_dir.resolve()
    output = args.output.resolve() if args.output is not None else base_scene.with_name(
        f"{base_scene.stem}_tcp_targets.xml"
    )

    if not base_scene.is_file():
        raise FileNotFoundError(f"Base scene XML not found: {base_scene}")
    if not pose_dir.is_dir():
        raise FileNotFoundError(f"Pose directory not found: {pose_dir}")

    center_pose_csv = pose_dir / f"object_{args.tcp_object_id:02d}_center_poses.csv"
    if not center_pose_csv.is_file():
        raise FileNotFoundError(f"Center-pose CSV not found: {center_pose_csv}")

    if args.visualization_mode != "targets_only":
        raise ValueError(f"Unsupported visualization mode: {args.visualization_mode}")

    tcp_target_pose = read_best_pose(center_pose_csv)
    pregrasp_position = compute_pregrasp_position(tcp_target_pose, args.pregrasp_offset)

    tree = ET.parse(base_scene)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"worldbody not found in {base_scene}")

    remove_existing_visualizations(worldbody)

    add_pose_body(
        worldbody=worldbody,
        body_name="tcp_target_pose",
        position=tcp_target_pose.position,
        quaternion=tcp_target_pose.quaternion,
        axis_length=args.axis_length,
        axis_radius=args.axis_radius,
        origin_radius=args.origin_radius,
        group=args.group,
    )
    add_pose_body(
        worldbody=worldbody,
        body_name="pregrasp_target_pose",
        position=pregrasp_position,
        quaternion=tcp_target_pose.quaternion,
        axis_length=args.axis_length,
        axis_radius=args.axis_radius,
        origin_radius=args.origin_radius,
        group=args.group,
    )

    rewrite_asset_paths_relative_to_output(root, base_scene, output)

    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(output, encoding="utf-8", xml_declaration=True)

    print(f"Wrote MuJoCo scene with 2 pose markers to: {output}")
    print("Axis convention: obj +Z = approach, obj X = closing, obj -Z = retreat/pregrasp.")
    print(
        f"tcp_target_pose: obj{tcp_target_pose.object_id}, grasp_id={tcp_target_pose.grasp_id}, "
        f"confidence={tcp_target_pose.confidence:.6f}, pos={fmt(tcp_target_pose.position)}, "
        f"quat(wxyz)={fmt(tcp_target_pose.quaternion)}"
    )
    print(
        f"pregrasp_target_pose: offset={args.pregrasp_offset:.6f} m along local -Z, "
        f"pos={fmt(pregrasp_position)}, quat(wxyz)={fmt(tcp_target_pose.quaternion)}"
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from openarm_control.config import (
    DEFAULT_BASE_SCENE,
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_PREGRASP_OFFSET_M,
    DEFAULT_SCENE_DIR,
    DEFAULT_TCP_AXIS_MAPPING,
    DEFAULT_TRAJECTORY_DIR,
    PREGRASP_CONTROL_TARGET_BODY_NAME,
    TCP_CONTROL_TARGET_BODY_NAME,
    VISUAL_PREGRASP_TARGET_BODY_NAME,
    VISUAL_TCP_TARGET_BODY_NAME,
    DEFAULT_PREGRASP_MPPI_CONFIG,
)
from openarm_control.grasp.types import GraspRunSpec


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TCP_AXIS_MAPPING_ARRAY = np.asarray(DEFAULT_TCP_AXIS_MAPPING, dtype=np.float32)


def resolve_project_path(path: Path) -> Path:
    """把用户输入路径统一解析为绝对路径；相对路径按项目根目录解释。"""
    path = Path(path).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def resolve_scene_dir(scene_dir: Path) -> Path:
    """解析并校验场景包目录。"""
    resolved = resolve_project_path(scene_dir)
    if not resolved.is_dir():
        raise FileNotFoundError(f"Scene directory does not exist: {resolved}")
    return resolved


def infer_base_scene(scene_dir: Path, explicit_base_scene: Path | None = None) -> Path:
    """从场景包推断基础 XML，或使用用户显式指定的 XML。"""
    if explicit_base_scene is not None:
        resolved = resolve_project_path(explicit_base_scene)
        if not resolved.is_file():
            raise FileNotFoundError(f"Base scene XML does not exist: {resolved}")
        return resolved

    if scene_dir.resolve() == DEFAULT_SCENE_DIR.resolve():
        return DEFAULT_BASE_SCENE.resolve()

    xml_candidates = sorted(scene_dir.glob("*.xml"))
    if len(xml_candidates) == 1:
        return xml_candidates[0].resolve()
    if not xml_candidates:
        raise FileNotFoundError(f"No XML scene found in scene directory: {scene_dir}")
    joined = ", ".join(candidate.name for candidate in xml_candidates)
    raise ValueError(
        f"Scene directory contains multiple XML files: {joined}. "
        "Please pass --base-scene explicitly."
    )


def resolve_tcp_pose_path(scene_dir: Path, explicit_tcp_pose: Path | None = None) -> Path:
    """解析抓取位姿文件路径；默认使用场景包中的 best_tcp_pose.npy。"""
    resolved = resolve_project_path(explicit_tcp_pose) if explicit_tcp_pose is not None else (scene_dir / "best_tcp_pose.npy").resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"TCP pose file does not exist: {resolved}")
    return resolved


def build_output_scene_path(base_scene: Path, explicit_output_scene: Path | None = None) -> Path:
    """生成目标场景输出路径，默认按基础 XML 文件名派生，避免不同场景互相覆盖。"""
    if explicit_output_scene is not None:
        return resolve_project_path(explicit_output_scene)
    return (PROJECT_ROOT / "scenes" / "generated" / f"{base_scene.stem}_tcp_targets.xml").resolve()


def infer_attach_body_name(base_scene: Path, fallback: str | None = "mug") -> str | None:
    """推断刚性附着应使用的 freejoint 根 body。

    现有场景通常是 <body name="mug"><freejoint .../><body name="mug_model">。
    附着必须作用在带 freejoint 的根 body 上，而不是视觉/碰撞子 body。
    """
    try:
        root = ET.parse(base_scene).getroot()
    except ET.ParseError:
        return fallback

    for body in root.findall(".//body"):
        if body.find("freejoint") is not None:
            return body.get("name", fallback)
    return fallback


def build_grasp_run_spec(args) -> GraspRunSpec:
    """根据命令行参数形成一次抓取运行的完整约束。"""
    scene_dir = resolve_scene_dir(args.scene_dir)
    base_scene = infer_base_scene(scene_dir, args.base_scene)
    tcp_pose_path = resolve_tcp_pose_path(scene_dir, args.tcp_pose)
    output_scene = build_output_scene_path(base_scene, args.output_scene)
    attach_body_name = infer_attach_body_name(base_scene, fallback="mug")

    return GraspRunSpec(
        scene_dir=scene_dir,
        base_scene=base_scene,
        tcp_pose_path=tcp_pose_path,
        output_scene=output_scene,
        checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
        predictor_mode=getattr(args, "predictor_mode", "pinn"),
        trajectory_dir=DEFAULT_TRAJECTORY_DIR,
        trajectory_path=None,
        pregrasp_offset_m=float(args.pregrasp_offset),
        tcp_pose_index=int(args.tcp_pose_index),
        visual_tcp_body_name=VISUAL_TCP_TARGET_BODY_NAME,
        visual_pregrasp_body_name=VISUAL_PREGRASP_TARGET_BODY_NAME,
        tcp_control_body_name=TCP_CONTROL_TARGET_BODY_NAME,
        pregrasp_control_body_name=PREGRASP_CONTROL_TARGET_BODY_NAME,
        tcp_axis_mapping=DEFAULT_TCP_AXIS_MAPPING_ARRAY.copy(),
        attach_body_after_grasp_name=attach_body_name,
        grasp_reference_body_name=attach_body_name,
        place_body_position=getattr(args, "place_body_position", None),
        tcp_pose_in_object=None,
        pregrasp_pose_in_object=None,
        motion_limits=DEFAULT_PREGRASP_MPPI_CONFIG.motion_limits,
        headless=not bool(args.viewer),
        record_trajectory=DEFAULT_PREGRASP_MPPI_CONFIG.record_trajectory,
        playback_fps=DEFAULT_PREGRASP_MPPI_CONFIG.playback_fps,
        print_every=DEFAULT_PREGRASP_MPPI_CONFIG.print_every,
    )

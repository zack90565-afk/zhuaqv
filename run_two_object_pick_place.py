from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from openarm_control.config import PickPlaceTaskConfig, build_pregrasp_mppi_config
from openarm_control.grasp.estimation import apply_tcp_axis_mapping, build_pregrasp_pose, pose_to_object_frame
from openarm_control.grasp.scene_targets import generate_target_scene
from openarm_control.grasp.types import GraspRunSpec, GraspTargetSpec
from openarm_control.grasp.xml_utils import add_pose_body, rotation_matrix_to_quat_wxyz
from openarm_control.scene_utils import get_body_transform, load_model_from_path
from openarm_control.config import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_PREGRASP_MPPI_CONFIG,
    DEFAULT_TCP_AXIS_MAPPING,
    DEFAULT_TRAJECTORY_DIR,
    PREGRASP_CONTROL_TARGET_BODY_NAME,
    TCP_CONTROL_TARGET_BODY_NAME,
    VISUAL_PREGRASP_TARGET_BODY_NAME,
    VISUAL_TCP_TARGET_BODY_NAME,
)


PROJECT_ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = (
    PROJECT_ROOT
    / "scenes"
    / "bundles"
    / "openarm_left_grasp_scene_package"
    / "openarm_left_grasp_scene_package"
)
BASE_SCENE = PACKAGE_ROOT / "v1" / "openarm_left_table_scene.xml"
SPACED_2CM_BASE_SCENE = PACKAGE_ROOT / "v1" / "openarm_left_table_scene_spaced_2cm.xml"
ALL_SPACED_2CM_BASE_SCENE = PACKAGE_ROOT / "v1" / "openarm_left_table_scene_all_spaced_2cm.xml"
LATEST_ADJUSTED_BASE_SCENE = (
    PACKAGE_ROOT
    / "v1"
    / "openarm_left_table_scene_all_spaced_2cm_ramekin_thomas_neg_y_4cm_sonicare_x_pos_2cm_net.xml"
)
LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_BASE_SCENE = (
    PACKAGE_ROOT
    / "v1"
    / "openarm_left_table_scene_all_spaced_2cm_ramekin_thomas_neg_y_4cm_sonicare_x_pos_2cm_net_place_table_y_pos_10cm.xml"
)
OUTPUT_SCENE = PROJECT_ROOT / "scenes" / "generated" / "openarm_left_table_scene_two_object_tcp_targets.xml"
SPACED_2CM_OUTPUT_SCENE = (
    PROJECT_ROOT / "scenes" / "generated" / "openarm_left_table_scene_two_object_spaced_2cm_tcp_targets.xml"
)
ALL_SPACED_2CM_OUTPUT_SCENE = (
    PROJECT_ROOT / "scenes" / "generated" / "openarm_left_table_scene_two_object_all_spaced_2cm_tcp_targets.xml"
)
LATEST_ADJUSTED_OUTPUT_SCENE = (
    PROJECT_ROOT / "scenes" / "generated" / "openarm_left_table_scene_two_object_latest_adjusted_tcp_targets.xml"
)
LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_OUTPUT_SCENE = (
    PROJECT_ROOT
    / "scenes"
    / "generated"
    / "openarm_left_table_scene_two_object_latest_adjusted_place_table_y_pos_10cm_tcp_targets.xml"
)


TASK_SPECS = (
    {
        "label": "object1_cole_mug",
        "object_body_name": "cole_hardware_mug",
        "scene_dir": PACKAGE_ROOT / "Cole_Hardware_Mug_Classic_Blue",
        "tcp_pose_name": "best_tcp_pose.npy",
        "place_body_pose_name": "place_body_pose.npy",
    },
    {
        "label": "object2_granimals_wagon",
        "object_body_name": "granimals_wagon",
        "scene_dir": PACKAGE_ROOT / "Granimals_20_Wooden_ABC_Blocks_Wagon_g2TinmUGGHI",
        "tcp_pose_name": "best_tcp_pose.npy",
        "place_body_pose_name": "place_body_pose.npy",
    },
)

SPACED_2CM_TASK_SPECS = tuple(
    {
        **task_spec,
        "tcp_pose_name": "best_tcp_pose_spaced_2cm.npy",
        "place_body_pose_name": "place_body_pose_spaced_2cm.npy",
    }
    for task_spec in TASK_SPECS
)

ALL_SPACED_2CM_TASK_SPECS = tuple(
    {
        **task_spec,
        "tcp_pose_name": "best_tcp_pose_all_spaced_2cm.npy",
        "place_body_pose_name": "place_body_pose_spaced_2cm.npy",
    }
    for task_spec in TASK_SPECS
)

LATEST_ADJUSTED_TASK_SPECS = (
    ALL_SPACED_2CM_TASK_SPECS[0],
    {
        **ALL_SPACED_2CM_TASK_SPECS[1],
        "tcp_pose_name": "best_tcp_pose_all_spaced_2cm_closing_axis_flipped.npy",
    },
)

LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_TASK_SPECS = tuple(
    {
        **task_spec,
        "place_body_pose_name": "place_body_pose_spaced_2cm_place_table_y_pos_10cm.npy",
    }
    for task_spec in LATEST_ADJUSTED_TASK_SPECS
)

LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_HANDLE_TASK_SPECS = (
    {
        **LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_TASK_SPECS[0],
        "tcp_pose_name": "best_tcp_pose_all_spaced_2cm_handle.npy",
    },
    LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_TASK_SPECS[1],
)


def _load_transform(path: Path) -> np.ndarray:
    transform = np.asarray(np.load(path), dtype=np.float32)
    if transform.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform in {path}, got {transform.shape}")
    return transform


def _pose_to_position_quaternion(transform: np.ndarray):
    position = tuple(float(v) for v in transform[:3, 3])
    quaternion = rotation_matrix_to_quat_wxyz(transform[:3, :3].astype(float).tolist())
    return position, quaternion


def _make_run_spec(
    *,
    base_scene: Path,
    output_scene: Path,
    first_scene_dir: Path,
    first_tcp_pose_path: Path,
    first_place_position: tuple[float, float, float],
):
    axis_mapping = np.asarray(DEFAULT_TCP_AXIS_MAPPING, dtype=np.float32)
    return GraspRunSpec(
        scene_dir=first_scene_dir,
        base_scene=base_scene,
        tcp_pose_path=first_tcp_pose_path,
        output_scene=output_scene,
        checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
        predictor_mode="pinn",
        trajectory_dir=DEFAULT_TRAJECTORY_DIR,
        trajectory_path=None,
        pregrasp_offset_m=0.05,
        tcp_pose_index=0,
        visual_tcp_body_name=VISUAL_TCP_TARGET_BODY_NAME,
        visual_pregrasp_body_name=VISUAL_PREGRASP_TARGET_BODY_NAME,
        tcp_control_body_name=TCP_CONTROL_TARGET_BODY_NAME,
        pregrasp_control_body_name=PREGRASP_CONTROL_TARGET_BODY_NAME,
        tcp_axis_mapping=axis_mapping,
        attach_body_after_grasp_name="cole_hardware_mug",
        grasp_reference_body_name="cole_hardware_mug",
        place_body_position=first_place_position,
        tcp_pose_in_object=None,
        pregrasp_pose_in_object=None,
        motion_limits=DEFAULT_PREGRASP_MPPI_CONFIG.motion_limits,
        headless=True,
        record_trajectory=True,
        playback_fps=DEFAULT_PREGRASP_MPPI_CONFIG.playback_fps,
        print_every=DEFAULT_PREGRASP_MPPI_CONFIG.print_every,
    )


def _build_task(task_spec: dict, model, data) -> PickPlaceTaskConfig:
    scene_dir = Path(task_spec["scene_dir"]).resolve()
    object_body_name = str(task_spec["object_body_name"])
    tcp_pose_path = scene_dir / str(task_spec.get("tcp_pose_name", "best_tcp_pose.npy"))
    place_body_pose_path = scene_dir / str(task_spec.get("place_body_pose_name", "place_body_pose.npy"))
    tcp_pose = _load_transform(tcp_pose_path)
    place_body_pose = _load_transform(place_body_pose_path)
    pregrasp_pose = build_pregrasp_pose(tcp_pose, 0.05)
    tcp_control_pose = apply_tcp_axis_mapping(tcp_pose, np.asarray(DEFAULT_TCP_AXIS_MAPPING, dtype=np.float32))
    pregrasp_control_pose = apply_tcp_axis_mapping(pregrasp_pose, np.asarray(DEFAULT_TCP_AXIS_MAPPING, dtype=np.float32))
    object_transform = get_body_transform(model, data, object_body_name)
    return PickPlaceTaskConfig(
        object_body_name=object_body_name,
        scene_dir=scene_dir,
        tcp_pose_path=tcp_pose_path,
        place_body_pose_path=place_body_pose_path,
        place_body_position=tuple(float(v) for v in place_body_pose[:3, 3]),
        pregrasp_offset_m=0.05,
        tcp_control_pose=tcp_control_pose,
        pregrasp_control_pose=pregrasp_control_pose,
        tcp_pose_in_object=pose_to_object_frame(tcp_control_pose, object_transform),
        pregrasp_pose_in_object=pose_to_object_frame(pregrasp_control_pose, object_transform),
        label=str(task_spec["label"]),
    )


def _add_static_target_visualizations(
    scene_path: Path,
    base_scene: Path,
    tasks: tuple[PickPlaceTaskConfig, ...],
) -> None:
    import xml.etree.ElementTree as ET

    tree = ET.parse(scene_path)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"worldbody not found in {scene_path}")
    model = load_model_from_path(base_scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for idx, task in enumerate(tasks, start=1):
        object_transform = get_body_transform(model, data, task.object_body_name)
        grasp = np.asarray(object_transform @ task.tcp_pose_in_object, dtype=np.float32)
        pregrasp = np.asarray(object_transform @ task.pregrasp_pose_in_object, dtype=np.float32)
        place_body = object_transform.copy()
        place_body[:3, 3] = np.asarray(task.place_body_position, dtype=np.float32)
        body_to_tcp = np.linalg.inv(np.asarray(object_transform, dtype=np.float64)) @ np.asarray(grasp, dtype=np.float64)
        place = np.asarray(place_body, dtype=np.float64) @ body_to_tcp
        preplace_body = place_body.copy()
        preplace_body[2, 3] += DEFAULT_PREGRASP_MPPI_CONFIG.place_preheight_m
        preplace = np.asarray(preplace_body, dtype=np.float64) @ body_to_tcp
        for suffix, transform in (
            ("grasp_target_pose", grasp),
            ("pregrasp_target_pose", pregrasp),
            ("preplace_target_pose", preplace),
            ("place_target_pose", place),
        ):
            position, quaternion = _pose_to_position_quaternion(np.asarray(transform, dtype=np.float32))
            add_pose_body(
                worldbody=worldbody,
                body_name=f"object{idx}_{suffix}",
                position=position,
                quaternion=quaternion,
                axis_length=0.075,
                axis_radius=0.0035,
                origin_radius=0.007,
                group=0,
            )
    ET.indent(tree, space="  ")
    tree.write(scene_path, encoding="utf-8", xml_declaration=True)


def _parse_args():
    parser = argparse.ArgumentParser(description="Run a continuous two-object pick-and-place task.")
    parser.add_argument(
        "--scene-variant",
        choices=(
            "default",
            "spaced_2cm",
            "all_spaced_2cm",
            "latest_adjusted",
            "latest_adjusted_place_table_y_pos_10cm",
            "latest_adjusted_place_table_y_pos_10cm_handle",
        ),
        default="default",
        help="Use the original scene or one of the adjusted tabletop scene copies.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.scene_variant == "spaced_2cm":
        base_scene = SPACED_2CM_BASE_SCENE
        output_scene = SPACED_2CM_OUTPUT_SCENE
        task_specs = SPACED_2CM_TASK_SPECS
    elif args.scene_variant == "all_spaced_2cm":
        base_scene = ALL_SPACED_2CM_BASE_SCENE
        output_scene = ALL_SPACED_2CM_OUTPUT_SCENE
        task_specs = ALL_SPACED_2CM_TASK_SPECS
    elif args.scene_variant == "latest_adjusted":
        base_scene = LATEST_ADJUSTED_BASE_SCENE
        output_scene = LATEST_ADJUSTED_OUTPUT_SCENE
        task_specs = LATEST_ADJUSTED_TASK_SPECS
    elif args.scene_variant == "latest_adjusted_place_table_y_pos_10cm":
        base_scene = LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_BASE_SCENE
        output_scene = LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_OUTPUT_SCENE
        task_specs = LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_TASK_SPECS
    elif args.scene_variant == "latest_adjusted_place_table_y_pos_10cm_handle":
        base_scene = LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_BASE_SCENE
        output_scene = LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_OUTPUT_SCENE
        task_specs = LATEST_ADJUSTED_PLACE_TABLE_Y_POS_10CM_HANDLE_TASK_SPECS
    else:
        base_scene = BASE_SCENE
        output_scene = OUTPUT_SCENE
        task_specs = TASK_SPECS

    model = load_model_from_path(base_scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tasks = tuple(_build_task(spec, model, data) for spec in task_specs)
    first = tasks[0]
    run_spec = _make_run_spec(
        base_scene=base_scene,
        output_scene=output_scene,
        first_scene_dir=first.scene_dir,
        first_tcp_pose_path=first.tcp_pose_path,
        first_place_position=first.place_body_position,
    )
    target_spec = GraspTargetSpec(
        tcp_pose=_load_transform(first.tcp_pose_path),
        pregrasp_pose=build_pregrasp_pose(_load_transform(first.tcp_pose_path), first.pregrasp_offset_m),
        tcp_control_pose=np.asarray(first.tcp_control_pose, dtype=np.float32),
        pregrasp_control_pose=np.asarray(first.pregrasp_control_pose, dtype=np.float32),
        tcp_pose_in_object=np.asarray(first.tcp_pose_in_object, dtype=np.float32),
        pregrasp_pose_in_object=np.asarray(first.pregrasp_pose_in_object, dtype=np.float32),
    )
    run_spec = replace(
        run_spec,
        tcp_pose_in_object=target_spec.tcp_pose_in_object,
        pregrasp_pose_in_object=target_spec.pregrasp_pose_in_object,
    )
    generated_scene = generate_target_scene(run_spec, target_spec)
    _add_static_target_visualizations(generated_scene, base_scene, tasks)
    config = build_pregrasp_mppi_config(
        scene_path=generated_scene,
        checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
        predictor_mode="pinn",
        target_body_name=PREGRASP_CONTROL_TARGET_BODY_NAME,
        descent_target_body_name=TCP_CONTROL_TARGET_BODY_NAME,
        motion_limits=DEFAULT_PREGRASP_MPPI_CONFIG.motion_limits,
        record_trajectory=True,
        trajectory_dir=DEFAULT_TRAJECTORY_DIR,
        playback_fps=DEFAULT_PREGRASP_MPPI_CONFIG.playback_fps,
        headless=True,
        print_every=DEFAULT_PREGRASP_MPPI_CONFIG.print_every,
        attach_body_after_grasp_name=first.object_body_name,
        place_object_body_name=first.object_body_name,
        dynamic_grasp_reference_body_name=first.object_body_name,
        dynamic_tcp_pose_in_object=first.tcp_pose_in_object,
        dynamic_pregrasp_pose_in_object=first.pregrasp_pose_in_object,
        place_body_position=first.place_body_position,
        pick_place_tasks=tasks,
    )
    from openarm_control.grasp.execution import execute_grasp

    result = execute_grasp(config)
    print(
        "two_object_result="
        f"success={result.converged} final_phase={result.final_phase} "
        f"trajectory_path={result.trajectory_path} "
        f"final_pos_err={result.final_pos_err:.6f} final_ori_err_deg={result.final_ori_err_deg:.3f}"
    )
    return result


if __name__ == "__main__":
    main()

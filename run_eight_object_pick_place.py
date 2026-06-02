from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from openarm_control.config import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_PREGRASP_OFFSET_M,
    DEFAULT_PREGRASP_MPPI_CONFIG,
    DEFAULT_TCP_AXIS_MAPPING,
    DEFAULT_TRAJECTORY_DIR,
    PREGRASP_CONTROL_TARGET_BODY_NAME,
    PickPlaceTaskConfig,
    TCP_CONTROL_TARGET_BODY_NAME,
    VISUAL_PREGRASP_TARGET_BODY_NAME,
    VISUAL_TCP_TARGET_BODY_NAME,
    build_pregrasp_mppi_config,
)
from openarm_control.grasp.estimation import (
    apply_tcp_axis_mapping,
    build_pregrasp_pose,
    pose_to_object_frame,
)
from openarm_control.grasp.execution import execute_grasp
from openarm_control.grasp.scene_targets import generate_target_scene
from openarm_control.grasp.types import GraspRunSpec, GraspTargetSpec
from openarm_control.grasp.xml_utils import add_pose_body, rotation_matrix_to_quat_wxyz
from openarm_control.math.pose import orientation_error, transform_to_pos_rot6d
from openarm_control.scene_utils import get_body_transform, load_model_from_path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TASK_JSON = (
    PROJECT_ROOT
    / "generated_place_poses_ypos10cm_scene_xneg5cm_grasp_xneg15cm_yneg3cm"
    / "eight_object_pick_place_sequence_jetson.json"
)
DEFAULT_OUTPUT_SCENE = (
    PROJECT_ROOT
    / "scenes"
    / "generated"
    / "openarm_left_table_scene_eight_object_ypos10cm_scene_xneg5cm_grasp_xneg15cm_yneg3cm_tcp_targets.xml"
)
DEFAULT_GRASP_WIDTHS_JSON = (
    PROJECT_ROOT
    / "best_tcp_poses_contact_center"
    / "best_tcp_poses_contact_center"
    / "best_tcp_poses.json"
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


def _parse_vec3(x: float, y: float, z: float) -> np.ndarray:
    return np.asarray([float(x), float(y), float(z)], dtype=np.float32)


def _optional_vec3(value) -> tuple[float, float, float] | None:
    if value is None:
        return None
    values = tuple(float(v) for v in value)
    if len(values) != 3:
        raise ValueError(f"Expected a 3D vector, got {value!r}")
    return values


def _shift_transform(transform: np.ndarray, shift_xyz: np.ndarray) -> np.ndarray:
    shifted = np.asarray(transform, dtype=np.float32).copy()
    shifted[:3, 3] = shifted[:3, 3] + np.asarray(shift_xyz, dtype=np.float32).reshape(3)
    return shifted


def _shift_suffix(shift_xyz: np.ndarray) -> str:
    def fmt(value: float) -> str:
        scaled = int(round(float(value) * 1000.0))
        sign = "p" if scaled >= 0 else "n"
        return f"{sign}{abs(scaled)}"

    shift_xyz = np.asarray(shift_xyz, dtype=np.float32).reshape(3)
    return f"x{fmt(shift_xyz[0])}_y{fmt(shift_xyz[1])}_z{fmt(shift_xyz[2])}"


def _load_task_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if "base_scene_path" not in payload:
        raise ValueError(f"Task JSON is missing base_scene_path: {path}")
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"Task JSON must contain a non-empty tasks list: {path}")
    return payload


def _load_grasp_widths(path: Path) -> dict[str, float]:
    if not path.exists():
        print(f"[eight_object] warning: grasp width file not found: {path}", flush=True)
        return {}
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    widths: dict[str, float] = {}
    for entry in payload.get("poses", []):
        name = entry.get("object_name")
        width = entry.get("width")
        if name is None or width is None:
            continue
        widths[str(name)] = float(width)
    return widths


def _filter_task_payload(payload: dict, skip_objects: tuple[str, ...]) -> dict:
    skip_set = {str(name).strip() for name in skip_objects if str(name).strip()}
    if not skip_set:
        return payload
    filtered_tasks = [task for task in payload["tasks"] if str(task.get("object_body_name", "")) not in skip_set]
    if not filtered_tasks:
        raise ValueError(f"All tasks were filtered out by --skip-object: {sorted(skip_set)}")
    filtered_payload = dict(payload)
    filtered_payload["tasks"] = filtered_tasks
    filtered_payload["task_order"] = [
        str(task.get("object_body_name", ""))
        for task in filtered_tasks
    ]
    filtered_payload["num_tasks"] = len(filtered_tasks)
    notes = list(filtered_payload.get("notes", []))
    notes.append(f"Skipped objects at runtime: {', '.join(sorted(skip_set))}")
    filtered_payload["notes"] = notes
    return filtered_payload


def _build_task(
    task_spec: dict,
    model,
    data,
    pregrasp_offset_m: float,
    grasp_tcp_shift_xyz: np.ndarray | None = None,
    grasp_widths: dict[str, float] | None = None,
) -> PickPlaceTaskConfig:
    object_body_name = str(task_spec["object_body_name"])
    tcp_pose_path = Path(task_spec["grasp_tcp_pose_path"]).resolve()
    place_body_pose_path = Path(task_spec["place_body_pose_path"]).resolve()
    scene_dir = tcp_pose_path.parent
    grasp_width_m = task_spec.get("grasp_width_m")
    if grasp_width_m is None and grasp_widths is not None:
        grasp_width_m = grasp_widths.get(object_body_name)

    tcp_pose = _load_transform(tcp_pose_path)
    if grasp_tcp_shift_xyz is not None:
        tcp_pose = _shift_transform(tcp_pose, grasp_tcp_shift_xyz)
    # Place poses are manually predefined for collision-safe placement. Do not
    # shift or recompute them when applying grasp-side preprocessing.
    place_body_pose = _load_transform(place_body_pose_path)
    place_tcp_pose_path = Path(task_spec["place_tcp_pose_path"]).resolve()
    place_tcp_pose = _load_transform(place_tcp_pose_path)
    preplace_tcp_pose = np.asarray(place_tcp_pose, dtype=np.float32).copy()
    preplace_tcp_pose[2, 3] += float(DEFAULT_PREGRASP_MPPI_CONFIG.place_preheight_m)
    pregrasp_pose = build_pregrasp_pose(tcp_pose, pregrasp_offset_m)

    axis_mapping = np.asarray(DEFAULT_TCP_AXIS_MAPPING, dtype=np.float32)
    tcp_control_pose = apply_tcp_axis_mapping(tcp_pose, axis_mapping)
    pregrasp_control_pose = apply_tcp_axis_mapping(pregrasp_pose, axis_mapping)
    place_tcp_control_pose = apply_tcp_axis_mapping(place_tcp_pose, axis_mapping)
    preplace_tcp_control_pose = apply_tcp_axis_mapping(preplace_tcp_pose, axis_mapping)
    object_transform = get_body_transform(model, data, object_body_name)
    return PickPlaceTaskConfig(
        object_body_name=object_body_name,
        scene_dir=scene_dir,
        tcp_pose_path=tcp_pose_path,
        place_body_pose_path=place_body_pose_path,
        place_body_position=tuple(float(v) for v in place_body_pose[:3, 3]),
        pregrasp_offset_m=float(pregrasp_offset_m),
        tcp_control_pose=tcp_control_pose,
        pregrasp_control_pose=pregrasp_control_pose,
        tcp_pose_in_object=pose_to_object_frame(tcp_control_pose, object_transform),
        pregrasp_pose_in_object=pose_to_object_frame(pregrasp_control_pose, object_transform),
        place_body_pose=np.asarray(place_body_pose, dtype=np.float32),
        place_tcp_control_pose=place_tcp_control_pose,
        preplace_tcp_control_pose=preplace_tcp_control_pose,
        grasp_width_m=None if grasp_width_m is None else float(grasp_width_m),
        base_pick_anchor_xyz=_optional_vec3(task_spec.get("base_pick_anchor_xyz")),
        base_place_anchor_xyz=_optional_vec3(task_spec.get("base_place_anchor_xyz")),
        label=str(task_spec.get("label") or f"object{int(task_spec.get('task_index', 0)) + 1}_{object_body_name}"),
    )


def _build_shifted_scene_copy(
    base_scene: Path,
    output_scene: Path,
    object_body_names: tuple[str, ...],
    shift_xyz: np.ndarray,
) -> Path:
    shift_xyz = np.asarray(shift_xyz, dtype=np.float32).reshape(3)
    tree = ET.parse(base_scene)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"worldbody not found in {base_scene}")

    object_name_set = {str(name) for name in object_body_names}
    updated_count = 0
    for body in worldbody.iter("body"):
        body_name = body.get("name")
        if body_name not in object_name_set:
            continue
        pos_text = body.get("pos")
        if pos_text is None:
            raise ValueError(f"Body '{body_name}' in {base_scene} is missing pos.")
        pos = np.fromstring(pos_text, sep=" ", dtype=np.float32)
        if pos.shape != (3,):
            raise ValueError(f"Body '{body_name}' has invalid pos '{pos_text}'.")
        shifted_pos = pos + shift_xyz
        body.set("pos", " ".join(f"{float(value):.8f}" for value in shifted_pos))
        updated_count += 1

    if updated_count != len(object_name_set):
        missing = sorted(object_name_set.difference({body.get('name') for body in worldbody.iter('body')}))
        raise ValueError(
            f"Expected to shift {len(object_name_set)} object bodies in {base_scene}, "
            f"updated={updated_count}, missing={missing}"
        )

    output_scene.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(str(output_scene), encoding="utf-8", xml_declaration=True)
    return output_scene.resolve()


def _check_shifted_grasp_reachability(
    *,
    base_scene: Path,
    task_specs: list[dict],
    grasp_tcp_shift_xyz: np.ndarray,
) -> list[dict]:
    from openarm_control.solvers.pose_solver import MPPIPoseSolver

    axis_mapping = np.asarray(DEFAULT_TCP_AXIS_MAPPING, dtype=np.float32)
    first_pose = _shift_transform(_load_transform(Path(task_specs[0]["grasp_tcp_pose_path"]).resolve()), grasp_tcp_shift_xyz)
    first_target = apply_tcp_axis_mapping(first_pose, axis_mapping)
    solver = MPPIPoseSolver(
        scene_path=base_scene,
        checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
        predictor_mode="pinn",
        target_transform=first_target,
        num_samples=32,
        num_iterations=1,
    )
    results: list[dict] = []
    try:
        for task_spec in task_specs:
            object_body_name = str(task_spec["object_body_name"])
            tcp_pose = _shift_transform(_load_transform(Path(task_spec["grasp_tcp_pose_path"]).resolve()), grasp_tcp_shift_xyz)
            target_transform = apply_tcp_axis_mapping(tcp_pose, axis_mapping)
            solver.set_target_transform(target_transform, update_target_joint=True)
            if solver.target_q is None:
                results.append(
                    {
                        "object_body_name": object_body_name,
                        "reachable": False,
                        "reason": "target_q_none",
                        "pos_err": float("inf"),
                        "ori_err_deg": float("inf"),
                        "path_safe": False,
                        "path_max_penalty": float("inf"),
                    }
                )
                continue
            target_error = solver.evaluate_target_pose_error(solver.target_q, target_transform)
            path_metrics = solver.joint_motion_collision_metrics(solver.get_current_q(), solver.target_q)
            pos_err = float(target_error["pos_err"])
            ori_err_deg = float(target_error["ori_err_deg"])
            path_safe = bool(path_metrics["is_path_safe"])
            reachable = bool(
                pos_err <= float(DEFAULT_PREGRASP_MPPI_CONFIG.descent_grasp_ready_pos_tolerance)
                and ori_err_deg <= float(DEFAULT_PREGRASP_MPPI_CONFIG.descent_grasp_ready_ori_tolerance_deg)
                and path_safe
            )
            results.append(
                {
                    "object_body_name": object_body_name,
                    "reachable": reachable,
                    "reason": "ok" if reachable else "pose_error_or_path",
                    "pos_err": pos_err,
                    "ori_err_deg": ori_err_deg,
                    "path_safe": path_safe,
                    "path_max_penalty": float(path_metrics["max_penalty"]),
                }
            )
    finally:
        solver.close()
    return results


def _print_reachability_results(results: list[dict]) -> None:
    print("[eight_object] shifted grasp reachability check:", flush=True)
    for entry in results:
        print(
            "  "
            f"object={entry['object_body_name']} "
            f"reachable={entry['reachable']} "
            f"pos_err={entry['pos_err']:.5f} "
            f"ori_err_deg={entry['ori_err_deg']:.3f} "
            f"path_safe={entry['path_safe']} "
            f"path_max_penalty={entry['path_max_penalty']:.3f}",
            flush=True,
        )


def _make_run_spec(
    *,
    base_scene: Path,
    output_scene: Path,
    first: PickPlaceTaskConfig,
) -> GraspRunSpec:
    return GraspRunSpec(
        scene_dir=first.scene_dir,
        base_scene=base_scene,
        tcp_pose_path=first.tcp_pose_path,
        output_scene=output_scene,
        checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
        predictor_mode="pinn",
        trajectory_dir=DEFAULT_TRAJECTORY_DIR,
        trajectory_path=None,
        pregrasp_offset_m=first.pregrasp_offset_m,
        tcp_pose_index=0,
        visual_tcp_body_name=VISUAL_TCP_TARGET_BODY_NAME,
        visual_pregrasp_body_name=VISUAL_PREGRASP_TARGET_BODY_NAME,
        tcp_control_body_name=TCP_CONTROL_TARGET_BODY_NAME,
        pregrasp_control_body_name=PREGRASP_CONTROL_TARGET_BODY_NAME,
        tcp_axis_mapping=np.asarray(DEFAULT_TCP_AXIS_MAPPING, dtype=np.float32),
        attach_body_after_grasp_name=first.object_body_name,
        grasp_reference_body_name=first.object_body_name,
        place_body_position=first.place_body_position,
        tcp_pose_in_object=None,
        pregrasp_pose_in_object=None,
        motion_limits=DEFAULT_PREGRASP_MPPI_CONFIG.motion_limits,
        headless=True,
        record_trajectory=True,
        playback_fps=DEFAULT_PREGRASP_MPPI_CONFIG.playback_fps,
        print_every=DEFAULT_PREGRASP_MPPI_CONFIG.print_every,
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

        place = np.asarray(task.place_tcp_control_pose, dtype=np.float32)
        preplace = np.asarray(task.preplace_tcp_control_pose, dtype=np.float32)

        for suffix, transform in (
            ("grasp_target_pose", grasp),
            ("pregrasp_target_pose", pregrasp),
            ("preplace_target_pose", preplace),
            ("place_target_pose", place),
        ):
            position, quaternion = _pose_to_position_quaternion(np.asarray(transform, dtype=np.float32))
            add_pose_body(
                worldbody=worldbody,
                body_name=f"object{idx}_{task.object_body_name}_{suffix}",
                position=position,
                quaternion=quaternion,
                axis_length=0.075,
                axis_radius=0.0035,
                origin_radius=0.007,
                group=0,
            )

    ET.indent(tree, space="  ")
    tree.write(scene_path, encoding="utf-8", xml_declaration=True)


def _make_target_spec(first: PickPlaceTaskConfig, grasp_tcp_shift_xyz: np.ndarray | None = None) -> GraspTargetSpec:
    tcp_pose = _load_transform(first.tcp_pose_path)
    if grasp_tcp_shift_xyz is not None:
        tcp_pose = _shift_transform(tcp_pose, grasp_tcp_shift_xyz)
    pregrasp_pose = build_pregrasp_pose(tcp_pose, first.pregrasp_offset_m)
    return GraspTargetSpec(
        tcp_pose=tcp_pose,
        pregrasp_pose=pregrasp_pose,
        tcp_control_pose=np.asarray(first.tcp_control_pose, dtype=np.float32),
        pregrasp_control_pose=np.asarray(first.pregrasp_control_pose, dtype=np.float32),
        tcp_pose_in_object=np.asarray(first.tcp_pose_in_object, dtype=np.float32),
        pregrasp_pose_in_object=np.asarray(first.pregrasp_pose_in_object, dtype=np.float32),
    )


def _print_task_table(tasks: tuple[PickPlaceTaskConfig, ...]) -> None:
    print("[eight_object] task order:", flush=True)
    for idx, task in enumerate(tasks, start=1):
        place = ", ".join(f"{v:.6f}" for v in task.place_body_position)
        print(
            f"  {idx}. object={task.object_body_name} place_body_position=({place}) "
            f"tcp_pose={task.tcp_pose_path.name} grasp_width={task.grasp_width_m}",
            flush=True,
        )


def _pose_error(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    pos_a, rot_a = transform_to_pos_rot6d(np.asarray(a, dtype=np.float32))
    pos_b, rot_b = transform_to_pos_rot6d(np.asarray(b, dtype=np.float32))
    return (
        float(np.linalg.norm(pos_a - pos_b)),
        float(np.degrees(orientation_error(rot_a[None, :], rot_b)[0])),
    )


def _validate_task_relative_poses(model, data, tasks: tuple[PickPlaceTaskConfig, ...]) -> None:
    print("[eight_object] relative grasp pose consistency:", flush=True)
    max_pos_err = 0.0
    max_ori_err_deg = 0.0
    for task in tasks:
        object_transform = get_body_transform(model, data, task.object_body_name)
        reconstructed_tcp = np.asarray(object_transform @ task.tcp_pose_in_object, dtype=np.float32)
        reconstructed_pregrasp = np.asarray(object_transform @ task.pregrasp_pose_in_object, dtype=np.float32)
        tcp_pos_err, tcp_ori_err_deg = _pose_error(reconstructed_tcp, task.tcp_control_pose)
        pre_pos_err, pre_ori_err_deg = _pose_error(reconstructed_pregrasp, task.pregrasp_control_pose)
        max_pos_err = max(max_pos_err, tcp_pos_err, pre_pos_err)
        max_ori_err_deg = max(max_ori_err_deg, tcp_ori_err_deg, pre_ori_err_deg)
        print(
            "  "
            f"object={task.object_body_name} "
            f"tcp_rel_pos_err={tcp_pos_err:.8f}m "
            f"tcp_rel_ori_err={tcp_ori_err_deg:.5f}deg "
            f"pregrasp_rel_pos_err={pre_pos_err:.8f}m "
            f"pregrasp_rel_ori_err={pre_ori_err_deg:.5f}deg",
            flush=True,
        )
    if max_pos_err > 1e-5 or max_ori_err_deg > 1e-3:
        raise ValueError(
            "Task relative grasp poses are inconsistent with their active TCP pose files: "
            f"max_pos_err={max_pos_err:.8f}m max_ori_err={max_ori_err_deg:.5f}deg"
        )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run one continuous PINN pick-and-place process for the configured 8 objects."
    )
    parser.add_argument(
        "--task-json",
        type=Path,
        default=DEFAULT_TASK_JSON,
        help="Jetson/runtime task JSON containing the 8 object order and pose paths.",
    )
    parser.add_argument(
        "--output-scene",
        type=Path,
        default=DEFAULT_OUTPUT_SCENE,
        help="Generated MuJoCo XML with control targets and static target visualizations.",
    )
    parser.add_argument(
        "--pregrasp-offset",
        type=float,
        default=DEFAULT_PREGRASP_OFFSET_M,
        help="Pregrasp offset in meters, applied to every task.",
    )
    parser.add_argument(
        "--grasp-widths-json",
        type=Path,
        default=DEFAULT_GRASP_WIDTHS_JSON,
        help="Optional JSON exported from M2T2 containing per-object grasp widths.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only validate inputs and generate the target XML; do not run the simulation.",
    )
    parser.add_argument(
        "--skip-object",
        action="append",
        default=[],
        help="Object body name to skip at runtime. Can be passed multiple times.",
    )
    parser.add_argument(
        "--table-object-shift-x",
        type=float,
        default=0.0,
        help="World-frame X shift applied to all active tabletop objects and their grasp TCPs; predefined place poses stay unchanged.",
    )
    parser.add_argument(
        "--table-object-shift-y",
        type=float,
        default=0.0,
        help="World-frame Y shift applied to all active tabletop objects and their grasp TCPs; predefined place poses stay unchanged.",
    )
    parser.add_argument(
        "--table-object-shift-z",
        type=float,
        default=0.0,
        help="World-frame Z shift applied to all active tabletop objects and their grasp TCPs; predefined place poses stay unchanged.",
    )
    parser.add_argument(
        "--skip-shift-reachability-check",
        action="store_true",
        help="Skip the automatic PINN reachability precheck for shifted tabletop objects.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    full_task_json = _load_task_json(args.task_json.resolve())
    grasp_widths = _load_grasp_widths(args.grasp_widths_json.resolve())
    task_json = _filter_task_payload(full_task_json, tuple(args.skip_object))
    original_base_scene = Path(full_task_json["base_scene_path"]).resolve()
    output_scene = args.output_scene.resolve()
    table_object_shift_xyz = _parse_vec3(
        args.table_object_shift_x,
        args.table_object_shift_y,
        args.table_object_shift_z,
    )
    use_table_object_shift = bool(np.linalg.norm(table_object_shift_xyz) > 1e-9)

    if use_table_object_shift:
        print(
            "[eight_object] requested_table_object_shift="
            f"({table_object_shift_xyz[0]:.4f}, {table_object_shift_xyz[1]:.4f}, {table_object_shift_xyz[2]:.4f})",
            flush=True,
        )
        print(
            "[eight_object] predefined place body/TCP poses are collision-safe goals and will not be shifted "
            "by table-object grasp preprocessing.",
            flush=True,
        )
        if not args.skip_shift_reachability_check:
            reachability_results = _check_shifted_grasp_reachability(
                base_scene=original_base_scene,
                task_specs=full_task_json["tasks"],
                grasp_tcp_shift_xyz=table_object_shift_xyz,
            )
            _print_reachability_results(reachability_results)
            failed = [entry for entry in reachability_results if not bool(entry["reachable"])]
            if failed:
                failed_names = ", ".join(str(entry["object_body_name"]) for entry in failed)
                raise ValueError(
                    "Shifted grasp reachability precheck failed for: "
                    f"{failed_names}. Reduce the shift or pass --skip-shift-reachability-check to force generation."
                )
        shifted_scene_name = f"{original_base_scene.stem}_table_objects_{_shift_suffix(table_object_shift_xyz)}.xml"
        shifted_base_scene = original_base_scene.parent / shifted_scene_name
        base_scene = _build_shifted_scene_copy(
            original_base_scene,
            shifted_base_scene,
            tuple(str(task["object_body_name"]) for task in full_task_json["tasks"]),
            table_object_shift_xyz,
        )
        print(f"[eight_object] shifted_base_scene={base_scene}", flush=True)
    else:
        base_scene = original_base_scene

    model = load_model_from_path(base_scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    all_tasks = tuple(
        _build_task(
            spec,
            model,
            data,
            args.pregrasp_offset,
            grasp_tcp_shift_xyz=table_object_shift_xyz if use_table_object_shift else None,
            grasp_widths=grasp_widths,
        )
        for spec in full_task_json["tasks"]
    )
    tasks = tuple(
        _build_task(
            spec,
            model,
            data,
            args.pregrasp_offset,
            grasp_tcp_shift_xyz=table_object_shift_xyz if use_table_object_shift else None,
            grasp_widths=grasp_widths,
        )
        for spec in task_json["tasks"]
    )
    expected_tasks = int(task_json.get("num_tasks", len(tasks)))
    if len(tasks) != expected_tasks:
        print(f"[eight_object] warning: expected {expected_tasks} tasks, loaded {len(tasks)}", flush=True)
    if args.skip_object:
        print(f"[eight_object] skipped_objects={', '.join(args.skip_object)}", flush=True)
    print("[eight_object] validating all configured tasks before runtime filtering.", flush=True)
    _validate_task_relative_poses(model, data, all_tasks)
    _print_task_table(tasks)

    first = tasks[0]
    run_spec = _make_run_spec(base_scene=base_scene, output_scene=output_scene, first=first)
    target_spec = _make_target_spec(
        first,
        grasp_tcp_shift_xyz=table_object_shift_xyz if use_table_object_shift else None,
    )
    run_spec = replace(
        run_spec,
        tcp_pose_in_object=target_spec.tcp_pose_in_object,
        pregrasp_pose_in_object=target_spec.pregrasp_pose_in_object,
    )
    generated_scene = generate_target_scene(run_spec, target_spec)
    _add_static_target_visualizations(generated_scene, base_scene, tasks)
    print(f"[eight_object] generated_scene={generated_scene}", flush=True)
    if args.prepare_only:
        print("[eight_object] prepare_only=true, skip simulation.", flush=True)
        return generated_scene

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

    result = execute_grasp(config)
    print(
        "eight_object_result="
        f"success={result.converged} final_phase={result.final_phase} "
        f"trajectory_path={result.trajectory_path} "
        f"final_pos_err={result.final_pos_err:.6f} final_ori_err_deg={result.final_ori_err_deg:.3f}",
        flush=True,
    )
    return result


if __name__ == "__main__":
    main()

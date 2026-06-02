# 鎶撳彇鐘舵€佹満鐨勬帶鍒跺弬鏁扮粺涓€鏉ヨ嚜 openarm_control/config.py銆?# 鏈枃浠跺彧淇濈暀鐘舵€佹満閫昏緫锛屼笉鍦ㄦ墽琛岃繃绋嬩腑閲嶆柊鍐欐 MPPI銆両K銆亀aypoint 鎴栭樁娈甸槇鍊笺€?
from __future__ import annotations

import json
import signal
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from openarm_control.analysis.plot_mppi_run_metrics import (
    generate_mppi_tracking_plot,
    generate_pregrasp_cost_plot,
)
from openarm_control.config import DEFAULT_PREGRASP_MPPI_CONFIG, PickPlaceTaskConfig, PregraspMPPIConfig
from openarm_control.controllers.computed_torque import LeftArmInnerLoopController
from openarm_control.controllers.gripper import LeftGripperController
from openarm_control.costs.rollout_cost import (
    build_descent_position_cost_evaluator,
    build_pose_alignment_cost_evaluator,
)
from openarm_control.math.pose import orientation_error, transform_to_pos_rot6d
from openarm_control.solvers.pose_solver import MPPIPoseSolver
from openarm_control.scene_utils import get_body_transform
from openarm_control.grasp.estimation import pose_from_object_frame
from openarm_control.grasp.actions import (
    close_gripper,
    hold_arm_at_q,
    move_to_joint_target,
    open_gripper,
    set_gripper_aperture,
)
from openarm_control.grasp.motion_primitives import (
    build_cartesian_waypoint_path,
    build_limited_cartesian_step_target,
    bspline_resample_cartesian_positions,
    interpolate_cartesian_transform,
)
from openarm_control.grasp.utils import (
    apply_local_target_offset,
    build_place_tcp_targets,
    enforce_body_attachment,
    make_body_attachment,
    pregrasp_plateau_ready,
    within_stage_tolerance,
)
from openarm_control.trajectory_recording import TrajectoryRecorder, build_trajectory_output_path
from openarm_control.grasp.stages import GRIPPER_HOLD_PHASES, GraspPhase, POSE_TRACKING_PHASES
from openarm_control.grasp.types import GraspExecutionResult
from openarm_control.grasp.viewer import format_phase_mode, set_viewer_overlay

PHASE_DISPLAY_NAMES = {
    GraspPhase.PREGRASP_ALIGN.value: "pregrasp_align",
    GraspPhase.GRIPPER_OPEN.value: "gripper_open",
    GraspPhase.DESCENT_TO_GRASP.value: "descent_to_grasp",
    GraspPhase.GRIPPER_CLOSE.value: "gripper_close",
    GraspPhase.LIFT_AFTER_GRASP.value: "lift_after_grasp",
    GraspPhase.BASE_SHIFT_TO_PLACE.value: "base_shift_to_place",
    GraspPhase.PREPLACE_ALIGN.value: "preplace_align",
    GraspPhase.DESCENT_TO_PLACE.value: "descent_to_place",
    GraspPhase.GRIPPER_RELEASE.value: "gripper_release",
    GraspPhase.POST_RELEASE_CLOSE.value: "post_release_close",
    GraspPhase.POST_RELEASE_LIFT.value: "post_release_lift",
    GraspPhase.BASE_SHIFT_TO_PICK.value: "base_shift_to_pick",
    GraspPhase.RETURN_HOME.value: "return_home",
    "done": "done",
}

FAILURE_DISPLAY_NAMES = {
    "pregrasp_align_timeout": "pregrasp_align_timeout",
    "gripper_open_timeout": "gripper_open_timeout",
    "gripper_close_timeout": "gripper_close_timeout",
    "descent_to_grasp_timeout": "descent_to_grasp_timeout",
    "lift_after_grasp_timeout": "lift_after_grasp_timeout",
    "base_shift_to_place_timeout": "base_shift_to_place_timeout",
    "base_shift_to_pick_timeout": "base_shift_to_pick_timeout",
    "preplace_align_timeout": "preplace_align_timeout",
    "missing_preplace_target": "missing_preplace_target",
    "descent_to_place_timeout": "descent_to_place_timeout",
    "missing_place_target": "missing_place_target",
    "gripper_release_timeout": "gripper_release_timeout",
    "post_release_close_timeout": "post_release_close_timeout",
    "post_release_lift_timeout": "post_release_lift_timeout",
    "return_home_timeout": "return_home_timeout",
    "place_requires_attachment": "place_requires_attachment",
    "missing_place_object_body": "missing_place_object_body",
    "missing_place_reference_body": "missing_place_reference_body",
}

MODE_DISPLAY_NAMES = {
    "initializing": "initializing",
    "holding": "holding",
    "local_pose_refine": "local_pose_refine",
    "mppi_refine": "mppi_refine",
    "guided_target_q": "guided_target_q",
    "far_field_guided": "far_field_guided",
    "joint_home": "joint_home",
    "direct_mppi_refine": "direct_mppi_refine",
    "direct_local_pose_refine": "direct_local_pose_refine",
    "direct_model_pose_refine": "direct_model_pose_refine",
    "clearance_lift_mppi_refine": "clearance_lift_mppi_refine",
    "clearance_lift_local_pose_refine": "clearance_lift_local_pose_refine",
    "clearance_lift_model_pose_refine": "clearance_lift_model_pose_refine",
}

LEFT_GRIPPER_CENTER_GEOM_NAMES = (
    "openarm_left_right_finger_collision",
    "openarm_left_left_finger_collision",
)


def _phase_text(phase_name: str) -> str:
    name = PHASE_DISPLAY_NAMES.get(str(phase_name), str(phase_name))
    return f"{name}({phase_name})"


def _failure_text(reason: str | None) -> str:
    if reason is None:
        return "-"
    return FAILURE_DISPLAY_NAMES.get(str(reason), str(reason))


def _mode_text(mode_label: str) -> str:
    raw = str(mode_label)
    if ":" not in raw:
        return MODE_DISPLAY_NAMES.get(raw, raw)
    phase, mode = raw.split(":", 1)
    return f"{_phase_text(phase)} / {MODE_DISPLAY_NAMES.get(mode, mode)}"


def _format_optional_float(value: float | None, suffix: str = "") -> str:
    if value is None or not np.isfinite(float(value)):
        return "-"
    return f"{float(value):.5f}{suffix}"


def _format_debug_bool(value) -> str:
    if value is None:
        return "-"
    return "yes" if bool(value) else "no"


def run_pipeline(
    config: PregraspMPPIConfig | None = None,
    event_callback=None,
    action_gate_callback=None,
) -> GraspExecutionResult:
    """杩愯涓€娆″畬鏁存姄鍙栨祦绋嬨€?
    鐘舵€佹満椤哄簭锛?    1. 棰勬姄鍙栦綅濮垮榻愶紱
    2. 寮犲紑澶圭埅锛?    3. 娌跨瑳鍗″皵鐩寸嚎鎺ヨ繎鏈€缁堟姄鍙栦綅濮匡紱
    4. 闂悎澶圭埅骞剁瓑寰呮帴瑙︾ǔ瀹氾紱
    5. 鍙€夛細澶圭揣鍚庡悜涓婃姮鍗囥€?    """
    config = DEFAULT_PREGRASP_MPPI_CONFIG if config is None else config
    task_sequence = tuple(getattr(config, "pick_place_tasks", ()) or ())
    multi_task_enabled = len(task_sequence) > 0
    current_task_index = 0
    current_task: PickPlaceTaskConfig | None = task_sequence[0] if multi_task_enabled else None

    def emit_action_completed(action_name: str, conditions: tuple[str, ...], **metrics) -> None:
        event = {
            "event": "action_completed",
            "action": action_name,
            "conditions": tuple(conditions),
            "metrics": dict(metrics),
        }
        if event_callback is None:
            pass
        else:
            event_callback(event)
        if action_gate_callback is not None:
            action_gate_callback(event)

    def active_object_body_name() -> str | None:
        if current_task is not None:
            return str(current_task.object_body_name)
        return config.attach_body_after_grasp_name

    def active_place_object_body_name() -> str | None:
        if current_task is not None:
            return str(current_task.object_body_name)
        return config.place_object_body_name or config.attach_body_after_grasp_name

    def active_place_body_position() -> tuple[float, float, float] | None:
        if current_task is not None:
            return tuple(float(v) for v in current_task.place_body_position)
        if config.place_body_position is None:
            return None
        return tuple(float(v) for v in config.place_body_position)

    def active_gripper_open_target_aperture() -> float:
        _, aperture_max = gripper.get_aperture_limits()
        grasp_width = None if current_task is None else current_task.grasp_width_m
        if grasp_width is None:
            return float(aperture_max)
        return float(min(aperture_max, float(grasp_width) + float(config.gripper_grasp_width_open_margin_m)))

    def task_pick_anchor(task: PickPlaceTaskConfig | None) -> np.ndarray | None:
        if task is None or task.base_pick_anchor_xyz is None:
            return None
        return np.asarray(task.base_pick_anchor_xyz, dtype=np.float32).reshape(3)

    def task_place_anchor(task: PickPlaceTaskConfig | None) -> np.ndarray | None:
        if task is None or task.base_place_anchor_xyz is None:
            return None
        return np.asarray(task.base_place_anchor_xyz, dtype=np.float32).reshape(3)

    def annotate_debug(debug_dict: dict | None) -> dict:
        debug_dict = {} if debug_dict is None else debug_dict
        debug_dict["task_index"] = float(current_task_index)
        debug_dict["object_body_name"] = active_object_body_name() or ""
        if dynamic_grasp_filter_debug:
            debug_dict.update(dynamic_grasp_filter_debug)
        try:
            debug_dict.update(solver.get_current_tcp_jacobian_singularity_metrics())
            debug_dict.update(solver.get_current_joint_limit_metrics())
        except Exception:
            pass
        return debug_dict

    # Solver owns the single MuJoCo model/data used by the whole state machine.
    solver = MPPIPoseSolver(
        scene_path=config.scene_path,
        checkpoint_dir=config.checkpoint_dir,
        target_transform=None,
        horizon=config.horizon,
        num_samples=config.samples,
        num_iterations=config.iterations,
        temperature=config.temperature,
        delta_q_limit=config.delta_q_limit,
        noise_sigma=config.noise_sigma,
        predictor_mode=config.predictor_mode,
        pose_solver_tuning=config.pose_solver_tuning,
        rollout_cost_tuning=config.rollout_cost_tuning,
        collision_tuning=config.collision_tuning,
    )
    inner_loop = LeftArmInnerLoopController(solver.model, solver.data)
    gripper = LeftGripperController(solver.model, solver.data)
    pose_alignment_cost = build_pose_alignment_cost_evaluator(config.rollout_cost_tuning)
    descent_alignment_cost = build_descent_position_cost_evaluator(config.rollout_cost_tuning)
    home_q = (
        solver.get_current_q()
        if config.home_q is None
        else np.asarray(config.home_q, dtype=np.float64).reshape(7)
    )
    home_q = np.asarray(home_q, dtype=np.float64).copy()
    home_q[1] = np.clip(
        home_q[1] + float(config.return_home_q2_lift_rad),
        float(solver.q_mins[1]),
        float(solver.q_maxs[1]),
    )

    # Initial target is the current task pregrasp pose.
    pregrasp_target_transform = (
        np.asarray(current_task.pregrasp_control_pose, dtype=np.float32).copy()
        if current_task is not None
        else get_body_transform(solver.model, solver.data, config.target_body_name)
    )
    pregrasp_target_pos, pregrasp_target_rot6d = transform_to_pos_rot6d(pregrasp_target_transform)

    # Final grasp target is dynamically refreshed against the current object body.
    grasp_target_transform = apply_local_target_offset(
        (
            np.asarray(current_task.tcp_control_pose, dtype=np.float32).copy()
            if current_task is not None
            else get_body_transform(solver.model, solver.data, config.descent_target_body_name)
        ),
        config.descent_target_local_offset,
    )
    grasp_target_pos, grasp_target_rot6d = transform_to_pos_rot6d(grasp_target_transform)

    dynamic_grasp_reference_body_name = (
        str(current_task.object_body_name) if current_task is not None else config.dynamic_grasp_reference_body_name
    )
    dynamic_tcp_pose_in_object = (
        current_task.tcp_pose_in_object if current_task is not None else config.dynamic_tcp_pose_in_object
    )
    dynamic_pregrasp_pose_in_object = (
        current_task.pregrasp_pose_in_object if current_task is not None else config.dynamic_pregrasp_pose_in_object
    )
    filtered_grasp_target_transform = None
    raw_grasp_target_transform = None
    previous_raw_grasp_target_transform = None
    dynamic_grasp_filter_debug: dict[str, float] = {}
    descent_anchor_grasp_target_transform = None

    def _blend_rotation(current_rot: np.ndarray, target_rot: np.ndarray, alpha: float) -> np.ndarray:
        from openarm_control.grasp.motion_primitives import interpolate_cartesian_transform

        current_tf = np.eye(4, dtype=np.float32)
        target_tf = np.eye(4, dtype=np.float32)
        current_tf[:3, :3] = np.asarray(current_rot, dtype=np.float32)
        target_tf[:3, :3] = np.asarray(target_rot, dtype=np.float32)
        return interpolate_cartesian_transform(current_tf, target_tf, alpha)[:3, :3]

    def refresh_dynamic_grasp_targets():
        nonlocal pregrasp_target_transform, pregrasp_target_pos, pregrasp_target_rot6d
        nonlocal grasp_target_transform, grasp_target_pos, grasp_target_rot6d, filtered_grasp_target_transform
        nonlocal raw_grasp_target_transform, previous_raw_grasp_target_transform
        nonlocal dynamic_grasp_filter_debug
        if (
            dynamic_grasp_reference_body_name is None
            or dynamic_tcp_pose_in_object is None
        ):
            return
        object_transform = get_body_transform(solver.model, solver.data, dynamic_grasp_reference_body_name)
        if dynamic_pregrasp_pose_in_object is not None:
            pregrasp_target_transform = pose_from_object_frame(object_transform, dynamic_pregrasp_pose_in_object)
            pregrasp_target_pos, pregrasp_target_rot6d = transform_to_pos_rot6d(pregrasp_target_transform)
        tcp_pose_world = pose_from_object_frame(object_transform, dynamic_tcp_pose_in_object)
        dynamic_grasp_filter_debug = {}
        raw_grasp_target_transform = np.asarray(
            apply_local_target_offset(
                tcp_pose_world,
                config.descent_target_local_offset,
            ),
            dtype=np.float32,
        )
        previous_raw_transform = None if previous_raw_grasp_target_transform is None else previous_raw_grasp_target_transform.copy()
        if filtered_grasp_target_transform is None:
            filtered_grasp_target_transform = raw_grasp_target_transform.copy()
            dynamic_grasp_filter_debug = {
                "dynamic_target_raw_step_m": 0.0,
                "dynamic_target_filter_lag_m": 0.0,
                "dynamic_target_position_alpha": 1.0,
                "dynamic_target_orientation_alpha": 1.0,
            }
        else:
            in_descent = phase_name == GraspPhase.DESCENT_TO_GRASP.value
            alpha_pos = float(
                np.clip(
                    config.dynamic_target_descent_position_alpha if in_descent else config.dynamic_target_position_alpha,
                    0.0,
                    1.0,
                )
            )
            alpha_ori = float(
                np.clip(
                    config.dynamic_target_descent_orientation_alpha if in_descent else config.dynamic_target_orientation_alpha,
                    0.0,
                    1.0,
                )
            )
            raw_step_norm = 0.0
            if previous_raw_transform is not None:
                raw_step_norm = float(
                    np.linalg.norm(
                        np.asarray(raw_grasp_target_transform[:3, 3], dtype=np.float32)
                        - np.asarray(previous_raw_transform[:3, 3], dtype=np.float32)
                    )
                )
            filter_lag_norm = float(
                np.linalg.norm(
                    np.asarray(raw_grasp_target_transform[:3, 3], dtype=np.float32)
                    - np.asarray(filtered_grasp_target_transform[:3, 3], dtype=np.float32)
                )
            )
            prev_pos = filtered_grasp_target_transform[:3, 3].copy()
            target_pos = np.asarray(raw_grasp_target_transform[:3, 3], dtype=np.float32)
            filtered_grasp_target_transform[:3, 3] = prev_pos + alpha_pos * (target_pos - prev_pos)
            filtered_grasp_target_transform[:3, :3] = _blend_rotation(
                filtered_grasp_target_transform[:3, :3],
                np.asarray(raw_grasp_target_transform[:3, :3], dtype=np.float32),
                alpha_ori,
            )
            dynamic_grasp_filter_debug = {
                "dynamic_target_raw_step_m": float(raw_step_norm),
                "dynamic_target_filter_lag_m": float(filter_lag_norm),
                "dynamic_target_position_alpha": float(alpha_pos),
                "dynamic_target_orientation_alpha": float(alpha_ori),
            }
        grasp_target_transform = filtered_grasp_target_transform.copy()
        grasp_target_pos, grasp_target_rot6d = transform_to_pos_rot6d(grasp_target_transform)
        previous_raw_grasp_target_transform = raw_grasp_target_transform.copy()

    place_object_body_name = active_place_object_body_name()
    place_reference_body_transform = None
    if config.place_after_lift and place_object_body_name is not None:
        place_reference_body_transform = get_body_transform(solver.model, solver.data, place_object_body_name)

    # 鍒濆闃舵鍏堣拷韪鎶撳彇浣嶅Э锛屾墍鏈変綅濮胯宸兘浣跨敤鍚屼竴涓?pose_alignment_cost 璁＄畻銆?    solver.set_target_transform(pregrasp_target_transform)
    solver.set_cost_evaluator(pose_alignment_cost)
    solver.use_full_collision_environment()
    last_solver_target_transform = pregrasp_target_transform.copy()

    def set_solver_target_transform(
        target_transform: np.ndarray,
        force: bool = False,
        update_target_joint: bool = True,
    ) -> None:
        """Update solver target only when it changes."""
        nonlocal last_solver_target_transform
        target_transform = np.asarray(target_transform, dtype=np.float32)
        if (
            force
            or last_solver_target_transform is None
            or not np.allclose(last_solver_target_transform, target_transform, atol=1e-7, rtol=0.0)
        ):
            solver.set_target_transform(target_transform, update_target_joint=update_target_joint)
            last_solver_target_transform = target_transform.copy()

    def clear_solver_target_joint(reset_nominal: bool = True) -> None:
        """Clear cached target joint guidance."""
        nonlocal last_solver_target_transform
        solver.clear_target_joint(reset_nominal=reset_nominal)
        last_solver_target_transform = None

    def refresh_active_task_grasp_targets_once(reason: str, update_solver_target: bool = False) -> None:
        """Refresh the current object's grasp targets once when entering pregrasp."""
        nonlocal active_target_pos, active_target_rot6d, active_target_transform
        refresh_dynamic_grasp_targets()
        if phase_name == GraspPhase.PREGRASP_ALIGN.value:
            active_target_pos = pregrasp_target_pos
            active_target_rot6d = pregrasp_target_rot6d
            active_target_transform = pregrasp_target_transform
            if update_solver_target:
                set_solver_target_transform(pregrasp_target_transform, force=True)
        print(
            f"[target] task_index={current_task_index} object={active_object_body_name()} "
            f"reason={reason} pregrasp_refresh=true "
            f"pregrasp_pos={tuple(float(v) for v in pregrasp_target_transform[:3, 3])} "
            f"grasp_pos={tuple(float(v) for v in grasp_target_transform[:3, 3])}",
            flush=True,
        )

    completed_task_summaries: list[dict] = []
    state_snapshot_paths: list[str] = []

    def reset_phase_runtime_for_next_task() -> None:
        nonlocal hold_counter, phase_name, stage_step, hold_q, gripper_close_target_aperture
        nonlocal pregrasp_start_transform, pregrasp_progress, descent_start_transform, descent_command_transform
        nonlocal descent_progress, lift_start_transform, lift_target_transform, lift_progress
        nonlocal base_shift_start_transform, base_shift_total_delta, base_shift_applied_delta, base_shift_progress
        nonlocal base_shift_reason
        nonlocal preplace_start_transform, preplace_target_transform, place_start_transform, place_target_transform
        nonlocal place_progress, post_release_lift_start_transform, post_release_lift_target_transform
        nonlocal post_release_lift_progress, preplace_body_transform, place_body_transform
        nonlocal pregrasp_tcp_path, descent_tcp_path, lift_tcp_path, preplace_tcp_path, place_tcp_path
        nonlocal post_release_lift_tcp_path, place_release_status, attached_body, released_body_after_place
        nonlocal pregrasp_plateau_counter, previous_pregrasp_pos_err, filtered_grasp_target_transform
        nonlocal raw_grasp_target_transform, previous_raw_grasp_target_transform, dynamic_grasp_filter_debug
        nonlocal descent_anchor_grasp_target_transform, mode_label, gripper_open_target_aperture

        hold_counter = 0
        phase_name = GraspPhase.PREGRASP_ALIGN.value
        stage_step = 0
        hold_q = None
        gripper_close_target_aperture = None
        gripper_open_target_aperture = None
        pregrasp_start_transform = None
        pregrasp_progress = 0.0
        descent_start_transform = None
        descent_command_transform = None
        descent_progress = 0.0
        lift_start_transform = None
        lift_target_transform = None
        lift_progress = 0.0
        base_shift_start_transform = None
        base_shift_total_delta = np.zeros(3, dtype=np.float32)
        base_shift_applied_delta = np.zeros(3, dtype=np.float32)
        base_shift_progress = 0.0
        base_shift_reason = ""
        preplace_start_transform = None
        preplace_target_transform = None
        place_start_transform = None
        place_target_transform = None
        place_progress = 0.0
        post_release_lift_start_transform = None
        post_release_lift_target_transform = None
        post_release_lift_progress = 0.0
        preplace_body_transform = None
        place_body_transform = None
        pregrasp_tcp_path = None
        descent_tcp_path = None
        lift_tcp_path = None
        preplace_tcp_path = None
        place_tcp_path = None
        post_release_lift_tcp_path = None
        place_release_status = {
            "ready": False,
            "object_xy_err": float("inf"),
            "tcp_z_err": float("inf"),
            "collision_penalty": float("inf"),
            "collision_safe": False,
        }
        attached_body = None
        released_body_after_place = False
        pregrasp_plateau_counter = 0
        previous_pregrasp_pos_err = None
        filtered_grasp_target_transform = None
        raw_grasp_target_transform = None
        previous_raw_grasp_target_transform = None
        dynamic_grasp_filter_debug = {}
        descent_anchor_grasp_target_transform = None
        mode_label = "pregrasp_align:initializing"

    def activate_task(task_index: int) -> None:
        nonlocal current_task_index, current_task
        nonlocal pregrasp_target_transform, pregrasp_target_pos, pregrasp_target_rot6d
        nonlocal grasp_target_transform, grasp_target_pos, grasp_target_rot6d
        nonlocal dynamic_grasp_reference_body_name, dynamic_tcp_pose_in_object, dynamic_pregrasp_pose_in_object
        nonlocal place_object_body_name, place_reference_body_transform
        nonlocal active_target_pos, active_target_rot6d, active_target_transform

        current_task_index = int(task_index)
        current_task = task_sequence[current_task_index]
        dynamic_grasp_reference_body_name = str(current_task.object_body_name)
        dynamic_tcp_pose_in_object = current_task.tcp_pose_in_object
        dynamic_pregrasp_pose_in_object = current_task.pregrasp_pose_in_object
        place_object_body_name = str(current_task.object_body_name)
        place_reference_body_transform = get_body_transform(solver.model, solver.data, place_object_body_name)
        pregrasp_target_transform = np.asarray(current_task.pregrasp_control_pose, dtype=np.float32).copy()
        grasp_target_transform = apply_local_target_offset(
            np.asarray(current_task.tcp_control_pose, dtype=np.float32).copy(),
            config.descent_target_local_offset,
        )
        pregrasp_target_pos, pregrasp_target_rot6d = transform_to_pos_rot6d(pregrasp_target_transform)
        grasp_target_pos, grasp_target_rot6d = transform_to_pos_rot6d(grasp_target_transform)
        active_target_pos = pregrasp_target_pos
        active_target_rot6d = pregrasp_target_rot6d
        active_target_transform = pregrasp_target_transform
        reset_phase_runtime_for_next_task()
        refresh_active_task_grasp_targets_once("task_switch_start_pregrasp", update_solver_target=False)
        solver.use_full_collision_environment()
        set_solver_target_transform(pregrasp_target_transform, force=True)
        solver.set_cost_evaluator(pose_alignment_cost)
        clear_solver_target_joint(reset_nominal=True)
        print(
            f"[multi_object] switch task_index={current_task_index} "
            f"object={current_task.object_body_name} phase={phase_name}",
            flush=True,
        )

    def stage_mppi_params(stage: str) -> dict:
        mapping = {
            GraspPhase.PREGRASP_ALIGN.value: (
                config.pregrasp_mppi_delta_q_limit,
                config.pregrasp_mppi_noise_sigma,
                config.pregrasp_mppi_temperature,
                config.pregrasp_mppi_samples,
                config.pregrasp_mppi_iterations,
            ),
            GraspPhase.DESCENT_TO_GRASP.value: (
                config.descent_mppi_delta_q_limit,
                config.descent_mppi_noise_sigma,
                config.descent_mppi_temperature,
                config.descent_mppi_samples,
                config.descent_mppi_iterations,
            ),
            GraspPhase.LIFT_AFTER_GRASP.value: (
                config.lift_mppi_delta_q_limit,
                config.lift_mppi_noise_sigma,
                config.lift_mppi_temperature,
                config.lift_mppi_samples,
                config.lift_mppi_iterations,
            ),
            GraspPhase.PREPLACE_ALIGN.value: (
                config.preplace_mppi_delta_q_limit,
                config.preplace_mppi_noise_sigma,
                config.preplace_mppi_temperature,
                config.preplace_mppi_samples,
                config.preplace_mppi_iterations,
            ),
            GraspPhase.DESCENT_TO_PLACE.value: (
                config.place_descent_mppi_delta_q_limit,
                config.place_descent_mppi_noise_sigma,
                config.place_descent_mppi_temperature,
                config.place_descent_mppi_samples,
                config.place_descent_mppi_iterations,
            ),
        }
        delta_q_limit, noise_sigma, temperature, num_samples, num_iterations = mapping.get(
            stage,
            (None, None, None, None, None),
        )
        return {
            "delta_q_limit": delta_q_limit,
            "noise_sigma": noise_sigma,
            "temperature": temperature,
            "num_samples": num_samples,
            "num_iterations": num_iterations,
        }

    last_command_q_by_phase: dict[str, np.ndarray] = {}

    def command_filter_params(stage: str) -> tuple[float, float]:
        mapping = {
            GraspPhase.PREGRASP_ALIGN.value: (
                config.pregrasp_command_filter_alpha,
                config.pregrasp_command_filter_max_delta_q,
            ),
            GraspPhase.DESCENT_TO_GRASP.value: (
                config.descent_command_filter_alpha,
                config.descent_command_filter_max_delta_q,
            ),
            GraspPhase.LIFT_AFTER_GRASP.value: (
                config.lift_command_filter_alpha,
                config.lift_command_filter_max_delta_q,
            ),
            GraspPhase.PREPLACE_ALIGN.value: (
                config.preplace_command_filter_alpha,
                config.preplace_command_filter_max_delta_q,
            ),
            GraspPhase.DESCENT_TO_PLACE.value: (
                config.place_descent_command_filter_alpha,
                config.place_descent_command_filter_max_delta_q,
            ),
        }
        alpha, max_delta_q = mapping.get(
            stage,
            (config.default_command_filter_alpha, config.default_command_filter_max_delta_q),
        )
        return float(np.clip(alpha, 0.0, 1.0)), float(max(max_delta_q, 1e-6))

    def filter_joint_command(stage: str, q_raw: np.ndarray, q_current_now: np.ndarray, debug_dict: dict) -> np.ndarray:
        q_raw = np.asarray(q_raw, dtype=np.float32)
        q_current_now = np.asarray(q_current_now, dtype=np.float32)
        raw_delta = q_raw - q_current_now
        q_prev = last_command_q_by_phase.get(stage)
        if q_prev is None or q_prev.shape != q_raw.shape:
            q_prev = q_current_now
        q_prev = np.asarray(q_prev, dtype=np.float32)

        alpha, max_delta_q = command_filter_params(stage)
        if bool(config.command_filter_enabled):
            q_cmd = q_prev + alpha * (q_raw - q_prev)
            cmd_delta = q_cmd - q_current_now
            cmd_delta_abs_max = float(np.max(np.abs(cmd_delta))) if cmd_delta.size else 0.0
            if cmd_delta_abs_max > max_delta_q:
                q_cmd = q_current_now + cmd_delta * (max_delta_q / max(cmd_delta_abs_max, 1e-8))
        else:
            q_cmd = q_raw

        cmd_delta = q_cmd - q_current_now
        raw_delta_norm = float(np.linalg.norm(raw_delta))
        cmd_delta_norm = float(np.linalg.norm(cmd_delta))
        debug_dict["raw_joint_delta_norm"] = raw_delta_norm
        debug_dict["raw_joint_delta_max"] = float(np.max(np.abs(raw_delta))) if raw_delta.size else 0.0
        debug_dict["cmd_joint_delta_norm"] = cmd_delta_norm
        debug_dict["cmd_joint_delta_max"] = float(np.max(np.abs(cmd_delta))) if cmd_delta.size else 0.0
        debug_dict["command_filter_alpha"] = alpha if bool(config.command_filter_enabled) else 1.0
        debug_dict["command_filter_max_delta_q"] = max_delta_q
        debug_dict["command_filter_ratio"] = cmd_delta_norm / max(raw_delta_norm, 1e-8)
        last_command_q_by_phase[stage] = np.asarray(q_cmd, dtype=np.float32).copy()
        return q_cmd

    def evaluate_place_release_ready(
        *,
        tcp_transform: np.ndarray,
        q_current_eval: np.ndarray,
        collision_checker,
    ) -> dict:
        """Evaluate semantic readiness for release during place descent."""

        if place_body_transform is None or place_object_body_name is None:
            return {
                "ready": False,
                "object_xy_err": float("inf"),
                "tcp_z_err": float("inf"),
                "collision_penalty": float("inf"),
                "collision_safe": False,
            }
        object_transform = get_body_transform(solver.model, solver.data, place_object_body_name)
        object_xy_err = float(np.linalg.norm(object_transform[:2, 3] - place_body_transform[:2, 3]))
        tcp_z_err = float(abs(float(tcp_transform[2, 3]) - float(place_target_transform[2, 3])))
        collision_penalty = float(collision_checker.collision_penalty(q_current_eval)[0])
        collision_safe = bool(collision_penalty <= float(collision_checker.validity_tolerance))
        ready = bool(
            object_xy_err <= float(config.place_pos_tolerance)
            and tcp_z_err <= float(config.place_pos_tolerance)
        )
        return {
            "ready": ready,
            "object_xy_err": object_xy_err,
            "tcp_z_err": tcp_z_err,
            "collision_penalty": collision_penalty,
            "collision_safe": collision_safe,
        }

    def build_place_xy_candidates(primary_xy: tuple[float, float]) -> list[tuple[float, float]]:
        """Build candidate place XY positions."""
        x0, y0 = (float(primary_xy[0]), float(primary_xy[1]))
        candidates = []
        seen = set()
        for dx, dy in config.place_xy_candidate_offsets:
            xy = (round(x0 + dx, 4), round(y0 + dy, 4))
            if xy in seen:
                continue
            seen.add(xy)
            candidates.append(xy)
        return candidates

    def build_grasp_offset_place_targets(
        *,
        attachment: dict,
        grasp_tcp_transform: np.ndarray,
        local_offset_xyz: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float], dict]:
        """Build fixed place TCP targets from a grasp TCP offset."""
        place_tcp_transform = apply_local_target_offset(grasp_tcp_transform, local_offset_xyz)
        preplace_tcp_transform = np.asarray(place_tcp_transform, dtype=np.float32).copy()
        preplace_tcp_transform[2, 3] += float(config.place_preheight_m)

        tcp_to_body = np.asarray(attachment["tcp_to_body"], dtype=np.float64)
        place_body = np.asarray(place_tcp_transform, dtype=np.float64) @ tcp_to_body
        preplace_body = np.asarray(preplace_tcp_transform, dtype=np.float64) @ tcp_to_body
        place_xy = (float(place_body[0, 3]), float(place_body[1, 3]))
        debug = {
            "mode": "grasp_tcp_local_offset",
            "tcp_local_offset": tuple(float(v) for v in local_offset_xyz),
            "place_tcp_pos": tuple(float(v) for v in place_tcp_transform[:3, 3]),
            "preplace_tcp_pos": tuple(float(v) for v in preplace_tcp_transform[:3, 3]),
            "place_body_xy": place_xy,
        }
        return (
            preplace_tcp_transform.astype(np.float32),
            place_tcp_transform.astype(np.float32),
            preplace_body.astype(np.float32),
            place_body.astype(np.float32),
            place_xy,
            debug,
        )

    def build_fixed_body_place_targets(
        *,
        attachment: dict,
        reference_body_transform: np.ndarray,
        place_body_position: tuple[float, float, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float], dict]:
        """Build runtime place TCP targets from an explicit world-frame body target."""
        place_body = np.asarray(reference_body_transform, dtype=np.float32).copy()
        place_body[:3, 3] = np.asarray(place_body_position, dtype=np.float32).reshape(3)
        preplace_body = place_body.copy()
        preplace_body[2, 3] += float(config.place_preheight_m)

        body_to_tcp = np.linalg.inv(np.asarray(attachment["tcp_to_body"], dtype=np.float64))
        place_tcp = np.asarray(place_body, dtype=np.float64) @ body_to_tcp
        preplace_tcp = np.asarray(preplace_body, dtype=np.float64) @ body_to_tcp
        place_xy = (float(place_body[0, 3]), float(place_body[1, 3]))
        debug = {
            "mode": "fixed_place_body_position",
            "place_body_pos": tuple(float(v) for v in place_body[:3, 3]),
            "place_tcp_pos": tuple(float(v) for v in place_tcp[:3, 3]),
            "preplace_tcp_pos": tuple(float(v) for v in preplace_tcp[:3, 3]),
            "place_body_xy": place_xy,
        }
        return (
            preplace_tcp.astype(np.float32),
            place_tcp.astype(np.float32),
            preplace_body.astype(np.float32),
            place_body.astype(np.float32),
            place_xy,
            debug,
        )

    def build_predefined_place_targets(
        task: PickPlaceTaskConfig,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float], dict]:
        """Use the task's predefined place poses; do not recompute them from the grasp attachment."""
        if (
            task.place_body_pose is None
            or task.place_tcp_control_pose is None
            or task.preplace_tcp_control_pose is None
        ):
            raise RuntimeError(f"Task '{task.object_body_name}' is missing predefined place poses.")
        place_body = np.asarray(task.place_body_pose, dtype=np.float32).copy()
        preplace_body = place_body.copy()
        preplace_body[2, 3] += float(config.place_preheight_m)
        place_tcp = np.asarray(task.place_tcp_control_pose, dtype=np.float32).copy()
        preplace_tcp = np.asarray(task.preplace_tcp_control_pose, dtype=np.float32).copy()
        place_xy = (float(place_body[0, 3]), float(place_body[1, 3]))
        debug = {
            "mode": "predefined_place_pose",
            "place_body_pos": tuple(float(v) for v in place_body[:3, 3]),
            "place_tcp_pos": tuple(float(v) for v in place_tcp[:3, 3]),
            "preplace_tcp_pos": tuple(float(v) for v in preplace_tcp[:3, 3]),
            "place_body_xy": place_xy,
        }
        return preplace_tcp, place_tcp, preplace_body, place_body, place_xy, debug

    def select_reachable_place_targets(
        *,
        attachment: dict,
        reference_body_transform: np.ndarray,
        orientation_reference_transform: np.ndarray,
        primary_xy: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float], dict]:
        """Select the most reachable place target candidate."""
        q_current = solver.get_current_q()
        place_collision_checker = solver.get_approach_collision_checker()
        best = None
        desired_xy = np.asarray(primary_xy, dtype=np.float32)
        for candidate_xy in build_place_xy_candidates(primary_xy):
            candidate = build_place_tcp_targets(
                attachment=attachment,
                reference_body_transform=reference_body_transform,
                place_xy=candidate_xy,
                preheight_m=config.place_preheight_m,
                release_clearance_m=config.place_release_clearance_m,
                orientation_reference_transform=orientation_reference_transform,
            )
            candidate_preplace_target = candidate[0]
            set_solver_target_transform(candidate_preplace_target, force=True)
            target_q = None if solver.target_q is None else solver.target_q.copy()
            if target_q is None:
                continue
            target_error = solver.evaluate_target_pose_error(target_q, candidate_preplace_target)
            path_metrics = solver.joint_motion_collision_metrics(
                q_current,
                target_q,
                collision_checker=place_collision_checker,
            )
            xy_distance = float(np.linalg.norm(np.asarray(candidate_xy, dtype=np.float32) - desired_xy))
            pos_err = float(target_error["pos_err"])
            ori_err_deg = float(target_error["ori_err_deg"])
            endpoint_penalty = float(place_collision_checker.collision_penalty(target_q)[0])
            feasible = bool(
                path_metrics["is_path_safe"]
                and pos_err <= max(
                    float(config.place_candidate_min_pos_tolerance_m),
                    float(config.place_pos_tolerance) * float(config.place_candidate_pos_tolerance_scale),
                )
                and ori_err_deg <= max(
                    float(config.place_candidate_min_ori_tolerance_deg),
                    float(config.place_ori_tolerance_deg) * float(config.place_candidate_ori_tolerance_scale),
                )
            )
            score = (
                (0.0 if feasible else float(config.place_candidate_infeasible_penalty))
                + float(config.place_candidate_pos_weight) * pos_err
                + float(config.place_candidate_ori_weight) * ori_err_deg
                + float(config.place_candidate_xy_weight) * xy_distance
                + float(config.place_candidate_collision_weight) * endpoint_penalty
            )
            entry = {
                "targets": candidate,
                "xy": candidate_xy,
                "score": float(score),
                "feasible": feasible,
                "target_pos_err": pos_err,
                "target_ori_err_deg": ori_err_deg,
                "path_safe": bool(path_metrics["is_path_safe"]),
                "path_collision_max": float(path_metrics["max_penalty"]),
                "endpoint_penalty": endpoint_penalty,
            }
            if best is None or entry["score"] < best["score"]:
                best = entry
        if best is None:
            raise RuntimeError("No place candidate could be evaluated.")
        selected = best["targets"]
        clear_solver_target_joint(reset_nominal=True)
        return (*selected, best["xy"], best)

    def enter_preplace_align_after_lift(transition_reason: str, event_conditions: tuple[str, ...]) -> bool:
        nonlocal failure_reason, phase_name, stage_step, preplace_start_transform, preplace_tcp_path
        nonlocal place_progress, preplace_target_transform, place_target_transform
        nonlocal preplace_body_transform, place_body_transform
        nonlocal active_target_pos, active_target_rot6d, active_target_transform, mode_label, base_shift_reason
        if place_object_body_name is None:
            failure_reason = "missing_place_object_body"
            return False
        if place_reference_body_transform is None:
            failure_reason = "missing_place_reference_body"
            return False
        current_place_body_position = active_place_body_position()
        selected_place_debug = {}
        if current_task is not None and current_task.place_tcp_control_pose is not None:
            place_target_mode = "predefined_place_pose"
            (
                preplace_target_transform,
                place_target_transform,
                preplace_body_transform,
                place_body_transform,
                selected_place_xy,
                selected_place_debug,
            ) = build_predefined_place_targets(current_task)
        elif current_place_body_position is not None:
            place_target_mode = "fixed_place_body_position"
            (
                preplace_target_transform,
                place_target_transform,
                preplace_body_transform,
                place_body_transform,
                selected_place_xy,
                selected_place_debug,
            ) = build_fixed_body_place_targets(
                attachment=attached_body,
                reference_body_transform=place_reference_body_transform,
                place_body_position=current_place_body_position,
            )
        else:
            place_target_mode = str(config.place_target_mode).lower()
            selected_place_xy = tuple(float(v) for v in config.place_xy)
        if place_target_mode in {"fixed_place_body_position", "predefined_place_pose"}:
            pass
        elif place_target_mode == "grasp_tcp_local_offset":
            (
                preplace_target_transform,
                place_target_transform,
                preplace_body_transform,
                place_body_transform,
                selected_place_xy,
                selected_place_debug,
            ) = build_grasp_offset_place_targets(
                attachment=attached_body,
                grasp_tcp_transform=solver.get_current_tcp_transform(),
                local_offset_xyz=config.place_tcp_local_offset_from_grasp,
            )
        elif place_target_mode == "place_xy_candidates":
            place_orientation_mode = str(config.place_orientation_mode).lower()
            if place_orientation_mode == "held":
                place_orientation_reference_transform = (
                    np.asarray(solver.get_current_tcp_transform(), dtype=np.float64)
                    @ np.asarray(attached_body["tcp_to_body"], dtype=np.float64)
                ).astype(np.float32)
            elif place_orientation_mode == "initial":
                place_orientation_reference_transform = place_reference_body_transform
            else:
                failure_reason = f"unsupported_place_orientation_mode:{config.place_orientation_mode}"
                return False
            try:
                (
                    preplace_target_transform,
                    place_target_transform,
                    preplace_body_transform,
                    place_body_transform,
                    selected_place_xy,
                    selected_place_debug,
                ) = select_reachable_place_targets(
                    attachment=attached_body,
                    reference_body_transform=place_reference_body_transform,
                    orientation_reference_transform=place_orientation_reference_transform,
                    primary_xy=config.place_xy,
                )
            except RuntimeError as exc:
                failure_reason = str(exc)
                return False
        else:
            failure_reason = f"unsupported_place_target_mode:{config.place_target_mode}"
            return False

        phase_name = GraspPhase.PREPLACE_ALIGN.value
        stage_step = 0
        preplace_start_transform = solver.get_current_tcp_transform()
        preplace_tcp_path = None
        place_progress = 0.0
        solver.use_approach_collision_environment()
        set_solver_target_transform(preplace_target_transform, force=True)
        solver.set_cost_evaluator(pose_alignment_cost)
        clear_solver_target_joint(reset_nominal=True)
        active_target_pos, active_target_rot6d = transform_to_pos_rot6d(preplace_target_transform)
        active_target_transform = preplace_target_transform
        mode_label = "preplace_align:initializing"
        base_shift_reason = ""
        print(
            f"[state] phase={_phase_text(GraspPhase.PREPLACE_ALIGN.value)} "
            f"reason={transition_reason} pos_err={final_pos_err:.5f}m "
            f"ori_err={final_ori_err_deg:.2f}deg "
            f"place_mode={selected_place_debug.get('mode', place_target_mode)} "
            f"tcp_local_offset={selected_place_debug.get('tcp_local_offset', '-')} "
            f"place_tcp_pos={selected_place_debug.get('place_tcp_pos', tuple(float(v) for v in place_target_transform[:3, 3]))} "
            f"object_place_xy={tuple(float(v) for v in selected_place_xy)}"
        )
        emit_action_completed(
            "lift_after_grasp",
            event_conditions,
            pos_err=final_pos_err,
            ori_err_deg=final_ori_err_deg,
            place_xy=tuple(float(v) for v in selected_place_xy),
            place_target_mode=selected_place_debug.get("mode", place_target_mode),
            place_tcp_local_offset=selected_place_debug.get("tcp_local_offset"),
            place_tcp_pos=selected_place_debug.get("place_tcp_pos"),
        )
        return True

    def build_tcp_path_candidates(start_transform: np.ndarray, final_transform: np.ndarray, phase: str):
        start_transform = np.asarray(start_transform, dtype=np.float32)
        final_transform = np.asarray(final_transform, dtype=np.float32)
        candidates = []
        if bool(getattr(config, "tcp_path_include_direct_candidate", True)):
            candidates.append(
                (
                    "direct",
                    build_cartesian_waypoint_path(
                        start_transform,
                        final_transform,
                        waypoint_spacing_m=config.tcp_waypoint_spacing_m,
                        orientation_progress_exponent=config.tcp_path_orientation_progress_exponent,
                    ),
                )
            )
        return candidates

    def start_base_shift(phase: str, delta_xyz, reason: str = "base_shift") -> None:
        nonlocal phase_name, stage_step, hold_counter, hold_q, base_shift_reason
        nonlocal base_shift_start_transform, base_shift_total_delta, base_shift_applied_delta, base_shift_progress
        phase_name = phase
        stage_step = 0
        hold_counter = 0
        hold_q = solver.get_current_q()
        base_shift_reason = str(reason)
        base_shift_start_transform = solver.get_current_tcp_transform()
        base_shift_total_delta = np.asarray(delta_xyz, dtype=np.float32).reshape(3)
        base_shift_applied_delta = np.zeros(3, dtype=np.float32)
        base_shift_progress = 0.0
        clear_solver_target_joint(reset_nominal=True)

    def start_base_shift_to_anchor(
        phase: str,
        anchor_xyz,
        fallback_delta_xyz,
        reason: str = "base_shift_to_anchor",
    ) -> tuple[bool, np.ndarray]:
        nonlocal current_base_anchor_xyz
        anchor = None if anchor_xyz is None else np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
        if anchor is None:
            delta = np.asarray(fallback_delta_xyz, dtype=np.float32).reshape(3)
            next_anchor = np.asarray(current_base_anchor_xyz, dtype=np.float32) + delta
        else:
            delta = anchor - np.asarray(current_base_anchor_xyz, dtype=np.float32)
            next_anchor = anchor
        current_base_anchor_xyz = np.asarray(next_anchor, dtype=np.float32)
        delta = delta.astype(np.float32)
        if float(np.linalg.norm(delta)) <= 1e-6:
            return False, delta
        start_base_shift(phase, delta, reason=reason)
        return True, delta

    def enter_pregrasp_align_after_base_shift(transition_reason: str) -> None:
        nonlocal phase_name, stage_step, hold_counter, pregrasp_start_transform, pregrasp_progress
        nonlocal active_target_pos, active_target_rot6d, active_target_transform, mode_label, base_shift_reason
        phase_name = GraspPhase.PREGRASP_ALIGN.value
        stage_step = 0
        hold_counter = 0
        pregrasp_start_transform = None
        pregrasp_progress = 0.0
        solver.use_full_collision_environment()
        refresh_active_task_grasp_targets_once(transition_reason, update_solver_target=False)
        set_solver_target_transform(pregrasp_target_transform, force=True)
        solver.set_cost_evaluator(pose_alignment_cost)
        clear_solver_target_joint(reset_nominal=True)
        active_target_pos, active_target_rot6d = transform_to_pos_rot6d(pregrasp_target_transform)
        active_target_transform = pregrasp_target_transform
        mode_label = "pregrasp_align:initializing"
        base_shift_reason = ""
        print(
            f"[state] phase={_phase_text(GraspPhase.PREGRASP_ALIGN.value)} "
            f"reason={transition_reason} base_anchor={tuple(float(v) for v in current_base_anchor_xyz)}",
            flush=True,
        )

    def apply_base_shift_step() -> tuple[bool, dict]:
        nonlocal base_shift_applied_delta, base_shift_progress
        duration = max(float(config.base_shift_duration_s), float(config.command_dt))
        total_steps = max(1, int(np.ceil(duration / max(float(config.command_dt), 1e-6))))
        progress = min(1.0, float(stage_step) / float(total_steps))
        desired_delta = np.asarray(base_shift_total_delta, dtype=np.float32) * progress
        step_delta = desired_delta - np.asarray(base_shift_applied_delta, dtype=np.float32)
        if float(np.linalg.norm(step_delta)) > 1e-9:
            solver.shift_robot_base(step_delta)
            if attached_body is not None:
                enforce_body_attachment(solver, attached_body)
        base_shift_applied_delta = desired_delta.astype(np.float32)
        base_shift_progress = float(progress)
        return bool(progress >= 1.0 - 1e-6), {
            "best_cost": np.nan,
            "selected_source": "base_shift",
            "base_shift_progress": float(base_shift_progress),
            "base_shift_step_delta_x": float(step_delta[0]),
            "base_shift_step_delta_y": float(step_delta[1]),
            "base_shift_step_delta_z": float(step_delta[2]),
            "base_shift_total_delta_x": float(base_shift_total_delta[0]),
            "base_shift_total_delta_y": float(base_shift_total_delta[1]),
            "base_shift_total_delta_z": float(base_shift_total_delta[2]),
        }

    def descent_raw_observed_error() -> tuple[float, float]:
        if raw_grasp_target_transform is None:
            return float("inf"), float("inf")
        tcp_transform = solver.get_current_tcp_transform()
        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
        raw_pos, raw_rot6d = transform_to_pos_rot6d(raw_grasp_target_transform)
        raw_pos_err = float(np.linalg.norm(tcp_pos - raw_pos))
        raw_ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d[None, :], raw_rot6d)[0]))
        return raw_pos_err, raw_ori_err_deg

    def descent_grasp_geometry_ready() -> dict:
        result = {
            "ready": False,
            "available": False,
            "lateral_err_m": float("inf"),
            "lateral_tol_m": float("inf"),
            "plane_err_m": float("inf"),
            "plane_tol_m": float(config.descent_grasp_ready_geometry_plane_tolerance_m),
            "ori_err_deg": float("inf"),
            "ori_tol_deg": float(config.descent_grasp_ready_geometry_ori_tolerance_deg),
        }
        if not bool(getattr(config, "descent_grasp_ready_geometry_enabled", True)):
            return result
        if raw_grasp_target_transform is None:
            return result

        geom_ids = [
            mujoco.mj_name2id(solver.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
            for geom_name in LEFT_GRIPPER_CENTER_GEOM_NAMES
        ]
        if any(geom_id < 0 for geom_id in geom_ids):
            return result

        right_pos = np.asarray(solver.data.geom_xpos[geom_ids[0]], dtype=np.float64)
        left_pos = np.asarray(solver.data.geom_xpos[geom_ids[1]], dtype=np.float64)
        close_axis = right_pos - left_pos
        close_axis_norm = float(np.linalg.norm(close_axis))
        if close_axis_norm <= 1e-8:
            return result
        close_axis /= close_axis_norm

        tcp_transform = solver.get_current_tcp_transform()
        tcp_pos = np.asarray(tcp_transform[:3, 3], dtype=np.float64)
        approach_axis = np.asarray(tcp_transform[:3, 2], dtype=np.float64)
        approach_axis_norm = float(np.linalg.norm(approach_axis))
        if approach_axis_norm <= 1e-8:
            return result
        approach_axis /= approach_axis_norm

        center_pos = 0.5 * (right_pos + left_pos)
        raw_target_pos = np.asarray(raw_grasp_target_transform[:3, 3], dtype=np.float64)
        raw_pos, raw_rot6d = transform_to_pos_rot6d(raw_grasp_target_transform)
        _, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
        rel = raw_target_pos - center_pos
        lateral_err = abs(float(np.dot(rel, close_axis)))
        plane_vec = rel - close_axis * float(np.dot(rel, close_axis))
        plane_err = float(np.linalg.norm(plane_vec))
        half_aperture = max(0.0, 0.5 * float(gripper.get_aperture()))
        lateral_tol = float(
            np.clip(
                half_aperture + float(config.descent_grasp_ready_geometry_lateral_margin_m),
                float(config.descent_grasp_ready_geometry_min_lateral_tolerance_m),
                float(config.descent_grasp_ready_geometry_max_lateral_tolerance_m),
            )
        )
        ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d[None, :], raw_rot6d)[0]))
        plane_tol = float(config.descent_grasp_ready_geometry_plane_tolerance_m)
        ori_tol = float(config.descent_grasp_ready_geometry_ori_tolerance_deg)
        result.update(
            {
                "available": True,
                "lateral_err_m": lateral_err,
                "lateral_tol_m": lateral_tol,
                "plane_err_m": plane_err,
                "plane_tol_m": plane_tol,
                "ori_err_deg": ori_err_deg,
                "ori_tol_deg": ori_tol,
                "ready": bool(
                    lateral_err <= lateral_tol
                    and plane_err <= plane_tol
                    and ori_err_deg <= ori_tol
                ),
            }
        )
        return result

    def descent_grasp_ready(pos_err: float, ori_err_deg: float) -> bool:
        raw_pos_err, raw_ori_err_deg = descent_raw_observed_error()
        geometry = descent_grasp_geometry_ready()
        if bool(geometry.get("ready", False)):
            return True
        filtered_pos_guard = max(float(config.descent_grasp_ready_pos_tolerance) * 2.0, 0.035)
        filtered_ori_guard = max(float(config.descent_grasp_ready_ori_tolerance_deg) * 1.5, 10.0)
        return bool(
            raw_pos_err <= float(config.descent_grasp_ready_pos_tolerance)
            and raw_ori_err_deg <= float(config.descent_grasp_ready_ori_tolerance_deg)
            and pos_err <= filtered_pos_guard
            and ori_err_deg <= filtered_ori_guard
        )

    def tcp_path_obstacle_avoidance_hint(start_pos: np.ndarray, final_pos: np.ndarray) -> tuple[np.ndarray, float]:
        start_pos = np.asarray(start_pos, dtype=np.float32).reshape(3)
        final_pos = np.asarray(final_pos, dtype=np.float32).reshape(3)
        segment_xy = final_pos[:2] - start_pos[:2]
        segment_len = float(np.linalg.norm(segment_xy))
        if segment_len <= 1e-8:
            return np.zeros(3, dtype=np.float32), 0.0
        direction_xy = segment_xy / segment_len
        avoidance_xy = np.zeros(2, dtype=np.float32)
        strongest = 0.0
        obstacle_sets = [
            getattr(solver, "scene_object_points", np.zeros((0, 3), dtype=np.float32)),
            getattr(solver, "robot_static_points", np.zeros((0, 3), dtype=np.float32)),
        ]
        for box in getattr(solver, "table_obstacles", []):
            low = np.asarray(getattr(box, "low", np.zeros(3)), dtype=np.float32)
            high = np.asarray(getattr(box, "high", np.zeros(3)), dtype=np.float32)
            obstacle_sets.append(((low + high) * 0.5).reshape(1, 3))
        influence_radius = float(config.tcp_path_obstacle_influence_radius_m)
        for points in obstacle_sets:
            points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
            if points.size == 0:
                continue
            for point in points:
                rel_xy = point[:2] - start_pos[:2]
                along = float(np.dot(rel_xy, direction_xy))
                if along <= 0.0 or along >= segment_len:
                    continue
                nearest_xy = start_pos[:2] + direction_xy * along
                offset_xy = nearest_xy - point[:2]
                distance_xy = float(np.linalg.norm(offset_xy))
                if distance_xy >= influence_radius:
                    continue
                if distance_xy <= 1e-6:
                    offset_xy = np.asarray([direction_xy[1], -direction_xy[0]], dtype=np.float32)
                    distance_xy = 1.0
                strength = (influence_radius - distance_xy) / max(influence_radius, 1e-8)
                avoidance_xy += (offset_xy / distance_xy) * strength
                strongest = max(strongest, strength)
        norm = float(np.linalg.norm(avoidance_xy))
        if norm <= 1e-8:
            return np.zeros(3, dtype=np.float32), 0.0
        hint = np.asarray([avoidance_xy[0] / norm, avoidance_xy[1] / norm, 0.0], dtype=np.float32)
        return hint, float(strongest)

    def build_rrt_like_tcp_path_candidates(
        start_transform: np.ndarray,
        final_transform: np.ndarray,
        phase: str,
    ):
        """Build RRT-like TCP path candidates."""
        if phase != GraspPhase.PREGRASP_ALIGN.value:
            return []
        start_transform = np.asarray(start_transform, dtype=np.float32)
        final_transform = np.asarray(final_transform, dtype=np.float32)
        start_pos = start_transform[:3, 3]
        final_pos = final_transform[:3, 3]
        delta = final_pos - start_pos
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-6:
            return []

        lateral = np.asarray([delta[1], -delta[0], 0.0], dtype=np.float32)
        lateral_norm = float(np.linalg.norm(lateral))
        if lateral_norm > 1e-8:
            lateral /= lateral_norm
        else:
            lateral = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        avoidance_hint, avoidance_strength = tcp_path_obstacle_avoidance_hint(start_pos, final_pos)
        if avoidance_strength > 0.0:
            lateral = avoidance_hint

        rng = np.random.default_rng(20240527)
        candidates = []
        trial_count = max(
            int(getattr(config, "tcp_path_rrt_like_trials", 10)),
            int(len(config.tcp_path_lift_clearance_scales)) * 2,
        )
        for trial_idx in range(trial_count):
            alpha_1 = float(np.clip(0.20 + 0.05 * trial_idx, 0.15, 0.45))
            alpha_2 = float(np.clip(0.60 + 0.04 * trial_idx, 0.50, 0.88))
            lift_scale = float(config.tcp_path_lift_clearance_scales[trial_idx % len(config.tcp_path_lift_clearance_scales)])
            away_scale = float(config.tcp_path_lift_away_scales[trial_idx % len(config.tcp_path_lift_away_scales)])
            lift_height = max(float(start_pos[2]), float(final_pos[2])) + float(config.tcp_path_lift_clearance_m) * (
                lift_scale + float(config.tcp_path_obstacle_lift_scale) * avoidance_strength
            )
            side_direction = 1.0 if (avoidance_strength > 0.0 or trial_idx % 2 == 0) else -1.0
            side_shift = side_direction * min(
                float(config.tcp_path_lift_away_max_m),
                distance
                * away_scale
                * float(config.tcp_path_rrt_like_side_shift_scale)
                + float(config.tcp_path_obstacle_avoidance_shift_m) * avoidance_strength,
            )
            random_shift = float(rng.uniform(-0.5, 0.5)) * min(float(config.tcp_path_lift_away_max_m), 0.10)

            via_1 = start_pos * (1.0 - alpha_1) + final_pos * alpha_1 + lateral * (side_shift + random_shift)
            via_2 = start_pos * (1.0 - alpha_2) + final_pos * alpha_2 + lateral * (0.65 * side_shift + random_shift)
            via_1[2] = lift_height
            via_2[2] = max(lift_height, via_1[2])

            waypoints = build_cartesian_waypoint_path(
                start_transform,
                final_transform,
                waypoint_spacing_m=config.tcp_waypoint_spacing_m,
                via_positions=(via_1, via_2),
                orientation_progress_exponent=config.tcp_path_orientation_progress_exponent,
            )
            if len(waypoints) >= 4:
                smooth_positions = bspline_resample_cartesian_positions(
                    np.asarray([waypoint[:3, 3] for waypoint in waypoints], dtype=np.float32),
                    sample_count=len(waypoints),
                )
                if smooth_positions is not None:
                    smoothed_waypoints = []
                    denom = max(len(smooth_positions) - 1, 1)
                    for idx, position in enumerate(smooth_positions):
                        alpha = float(idx) / float(denom)
                        waypoint = interpolate_cartesian_transform(start_transform, final_transform, alpha)
                        waypoint[:3, 3] = np.asarray(position, dtype=np.float32)
                        smoothed_waypoints.append(waypoint)
                    waypoints = smoothed_waypoints
            candidates.append((f"rrt_like_{trial_idx + 1}", waypoints))
        return candidates

    def validate_tcp_waypoint_path(
        *,
        phase: str,
        candidate_name: str,
        waypoints: list[np.ndarray],
        q_start: np.ndarray,
        collision_checker,
        position_weights: tuple[float, float, float],
        orientation_weight: float,
        max_delta_q: float,
    ):
        q_cursor = np.asarray(q_start, dtype=np.float32).copy()
        max_penalty = 0.0
        mean_penalties = []
        min_hard_margin_m = float("inf")
        min_soft_margin_m = float("inf")
        has_hard_collision = False
        joint_waypoints = []
        # 楠岃瘉闃舵鎸?config.tcp_path_validation_waypoint_stride 瀛愰噰鏍锋鏌ワ紝
        stride = max(1, int(config.tcp_path_validation_waypoint_stride))
        check_indices = list(range(0, len(waypoints), stride))
        if waypoints and check_indices[-1] != len(waypoints) - 1:
            check_indices.append(len(waypoints) - 1)
        base_pos_limit = max(
            float(config.tcp_waypoint_reach_tolerance_m),
            float(config.tcp_path_validation_min_pos_tolerance_m),
            float(config.tcp_path_validation_pos_tolerance_spacing_scale)
            * float(config.tcp_waypoint_spacing_m),
        )
        pos_limit = min(
            base_pos_limit,
            float(config.tcp_path_validation_max_pos_tolerance_m),
        )
        ori_limit = max(
            float(config.tcp_waypoint_ori_tolerance_deg),
            float(config.tcp_path_validation_min_ori_tolerance_deg),
        )
        if bool(config.path_planning_debug_print):
            print(
                f"[path_planning] validate phase={_phase_text(phase)} candidate={candidate_name} "
                f"waypoints={len(waypoints)} check_points={len(check_indices)} "
                f"stride={stride} ik_steps={config.tcp_path_validation_ik_steps} "
                f"pos_limit={pos_limit:.4f}m ori_limit={ori_limit:.2f}deg",
                flush=True,
            )
        previous_waypoint_index = 0
        for waypoint_index in check_indices:
            waypoint = waypoints[waypoint_index]
            solver.set_target_transform(waypoint, update_target_joint=False)
            segment_waypoint_count = max(1, waypoint_index - previous_waypoint_index)
            validation_ik_steps = min(
                int(config.tcp_path_validation_max_ik_steps),
                int(config.tcp_path_validation_ik_steps)
                + int(config.tcp_path_validation_ik_steps_per_waypoint) * segment_waypoint_count,
            )
            if solver.predictor_mode == "mujoco":
                q_candidate = solver.solve_model_pose_target_q(
                    q_init=q_cursor,
                    nominal_q=q_cursor,
                    num_steps=validation_ik_steps,
                    position_weights=position_weights,
                    orientation_weight=orientation_weight,
                    damping=config.tcp_path_validation_model_damping,
                    max_delta_q=max_delta_q,
                    nullspace_gain=0.0,
                )
            else:
                q_candidate = solver.solve_local_pose_target_q(
                    q_init=q_cursor,
                    num_steps=validation_ik_steps,
                    position_weights=position_weights,
                    orientation_weight=orientation_weight,
                    damping=config.tcp_path_validation_local_damping,
                    max_delta_q=max_delta_q,
                    collision_checker=collision_checker,
                    collision_weight=config.tcp_path_validation_collision_weight,
                )
            err = solver.evaluate_target_pose_error(q_candidate, waypoint)
            metrics = solver.joint_motion_collision_metrics(
                q_cursor,
                q_candidate,
                collision_checker=collision_checker,
            )
            max_penalty = max(max_penalty, float(metrics["max_penalty"]))
            mean_penalties.append(float(metrics["mean_penalty"]))
            min_hard_margin_m = min(
                min_hard_margin_m,
                float(metrics.get("min_hard_margin_m", float("inf"))),
            )
            min_soft_margin_m = min(
                min_soft_margin_m,
                float(metrics.get("min_soft_margin_m", float("inf"))),
            )
            has_hard_collision = bool(has_hard_collision or metrics.get("has_hard_collision", False))
            pos_failed = float(err["pos_err"]) > pos_limit
            ori_failed = float(err["ori_err_deg"]) > ori_limit
            hard_collision = bool(metrics.get("has_hard_collision", False))
            collision_failed = bool(
                hard_collision
                or (
                    not bool(getattr(config, "tcp_path_allow_soft_collision_candidates", True))
                    and not bool(metrics["is_path_safe"])
                )
            )
            if bool(config.path_planning_debug_print):
                print(
                    f"[path_planning] check phase={_phase_text(phase)} candidate={candidate_name} "
                    f"waypoint={waypoint_index}/{max(len(waypoints) - 1, 0)} "
                    f"ik_steps={validation_ik_steps} "
                    f"pos_err={float(err['pos_err']):.5f}m/{pos_limit:.5f}m "
                    f"ori_err={float(err['ori_err_deg']):.2f}deg/{ori_limit:.2f}deg "
                    f"collision_safe={_format_debug_bool(metrics['is_path_safe'])} "
                    f"max_penalty={float(metrics['max_penalty']):.5f} "
                    f"mean_penalty={float(metrics['mean_penalty']):.5f}",
                    flush=True,
                )
            if (
                collision_failed
                or pos_failed
                or ori_failed
            ):
                failed_parts = []
                if collision_failed:
                    failed_parts.append("collision_unsafe")
                if pos_failed:
                    failed_parts.append("position_error_too_large")
                if ori_failed:
                    failed_parts.append("orientation_error_too_large")
                reason = ", ".join(failed_parts)
                if bool(config.path_planning_debug_print):
                    print(
                        f"[path_planning] candidate_failed phase={_phase_text(phase)} "
                        f"candidate={candidate_name} failed_waypoint={waypoint_index} reason={reason}",
                        flush=True,
                    )
                return {
                    "ok": False,
                    "failure_reason": reason,
                    "failure_waypoint_index": int(waypoint_index),
                    "pos_err": float(err["pos_err"]),
                    "ori_err_deg": float(err["ori_err_deg"]),
                    "path_safe": bool(metrics["is_path_safe"]),
                    "max_penalty": float(metrics["max_penalty"]),
                    "mean_penalty": float(metrics["mean_penalty"]),
                    "min_hard_margin_m": float(metrics.get("min_hard_margin_m", float("inf"))),
                    "min_soft_margin_m": float(metrics.get("min_soft_margin_m", float("inf"))),
                    "has_hard_collision": bool(metrics.get("has_hard_collision", False)),
                }
            joint_waypoints.append(q_candidate.copy())
            q_cursor = q_candidate.copy()
            previous_waypoint_index = waypoint_index
        return {
            "ok": True,
            "joint_waypoints": joint_waypoints,
            "max_penalty": float(max_penalty),
            "mean_penalty": float(np.mean(mean_penalties)) if mean_penalties else 0.0,
            "min_hard_margin_m": float(min_hard_margin_m),
            "min_soft_margin_m": float(min_soft_margin_m),
            "has_hard_collision": bool(has_hard_collision),
        }

    def compute_tcp_waypoint_path_length_m(
        start_transform: np.ndarray,
        waypoints: list[np.ndarray],
    ) -> float:
        """Compute Cartesian length of a TCP waypoint path."""

        if not waypoints:
            return 0.0
        cursor = np.asarray(start_transform, dtype=np.float32)[:3, 3]
        length_m = 0.0
        for waypoint in waypoints:
            waypoint_pos = np.asarray(waypoint, dtype=np.float32)[:3, 3]
            length_m += float(np.linalg.norm(waypoint_pos - cursor))
            cursor = waypoint_pos
        return float(length_m)

    def plan_tcp_waypoint_path(
        *,
        phase: str,
        start_transform: np.ndarray,
        final_transform: np.ndarray,
        collision_checker,
        position_weights: tuple[float, float, float],
        orientation_weight: float,
        max_delta_q: float,
    ):
        """
        涓哄綋鍓嶉樁娈佃鍒掍竴鏉″彲鎵ц鐨?TCP 璺爣璺緞锛屽苟浠庡涓€欓€夎矾寰勪腑閫夊嚭鏈€浼樻柟妗堛€?
        杩欎釜鍑芥暟鏈韩鈥滀笉鐩存帴椹卞姩鏈烘鑷傝繍鍔ㄢ€濓紝鑰屾槸鍏堝湪 TCP 绗涘崱灏旂┖闂撮噷鐢熸垚涓€缁?        涓棿浣嶅Э璺爣锛堟瘡涓?waypoint 閮藉悓鏃跺寘鍚綅缃拰濮挎€侊級锛屽啀鐢?IK + 纰版挒妫€鏌?        瀵硅繖浜涜矾鏍囧仛蹇€熺绾块獙璇併€傚悗缁姸鎬佹満
        浼氶€氳繃 `current_tcp_path_target(...)` 閫愪釜鍙栧嚭杩欎簺璺爣锛屼氦缁?        `solve_cartesian_pose_step(...)` 杞垚涓嬩竴姝ュ叧鑺傜洰鏍囥€?
        涓昏娴佺▼:
        1. 濡傛灉鍏抽棴浜?`config.plan_tcp_waypoints`锛岀洿鎺ヨ繑鍥?None锛岃〃绀洪€€鍖栦负鍘熸潵鐨?           鍗曟绗涘崱灏旂洰鏍囨帹杩涢€昏緫銆?        2. 鍩轰簬 `phase`銆佽捣鐐瑰拰缁堢偣鏋勯€犲€欓€?TCP 璺緞:
           - `direct`: 鐩存帴浠庤捣鐐硅蛋鍒扮粓鐐广€?           - `clearance_lift`: 鏌愪簺闃舵鍏堟姮楂樺埌瀹夊叏楂樺害锛屽啀姘村钩绉诲姩锛屾渶鍚庝笅闄嶃€?        3. 瀵规瘡鏉″€欓€夎矾寰勮皟鐢?`validate_tcp_waypoint_path(...)`:
           - 鎸?waypoint 瀛愰噰鏍锋鏌ユ瘡闅旇嫢骞茬偣鐨勫彲杈炬€э紱
           - 妫€鏌ョ浉閭诲叧鑺傛杩愬姩鏄惁瀹夊叏锛?           - 缁熻璺緞涓婄殑鏈€澶?骞冲潎纰版挒浠ｄ环銆?        4. 鐢ㄤ竴涓惎鍙戝紡璇勫垎鍑芥暟姣旇緝鍊欓€夎矾寰勶紝浼樺厛閫夋嫨:
           - 瀹為檯 TCP 璺緞鏇寸煭锛?           - 鏈€澶х鎾炰唬浠锋洿浣庯紱
           - 骞冲潎纰版挒浠ｄ环鏇翠綆銆?
        杩斿洖:
            None:
                鏈惎鐢ㄨ矾鏍囪鍒掞紝鎴栨墍鏈夊€欓€夎矾寰勯兘楠岃瘉澶辫触銆?            dict:
                {
            "name": 鍊欓€夎矾寰勫悕绉帮紝渚嬪 direct / clearance_lift,
            "waypoints": TCP 璺爣鍒楄〃锛屼緵鍚庣画閫愭娑堣垂,
            "path_length_m": 璇ヨ矾寰勭殑瀹為檯 TCP 绗涘崱灏旈暱搴?
            "index": 褰撳墠娑堣垂鍒扮殑璺爣涓嬫爣锛屽垵濮嬪寲涓?0,
            "score": 鍊欓€夎矾寰勬€诲垎锛岃秺浣庤秺浼?
            "max_penalty": 璺緞涓婄殑鏈€澶х鎾炴儵缃氬€?
            "mean_penalty": 璺緞涓婄殑骞冲潎纰版挒鎯╃綒鍊?
        }
        """
        if not bool(config.plan_tcp_waypoints) or (
            phase == GraspPhase.PREGRASP_ALIGN.value
            and not bool(config.pregrasp_plan_tcp_waypoints)
        ):
            return None

        if bool(getattr(config, "tcp_path_direct_interpolation_only", False)):
            waypoints = build_cartesian_waypoint_path(
                start_transform,
                final_transform,
                waypoint_spacing_m=config.tcp_waypoint_spacing_m,
                orientation_progress_exponent=config.tcp_path_orientation_progress_exponent,
            )
            path_length_m = compute_tcp_waypoint_path_length_m(start_transform, waypoints)
            if bool(config.path_planning_debug_print):
                start_pos = np.asarray(start_transform, dtype=np.float32)[:3, 3]
                final_pos = np.asarray(final_transform, dtype=np.float32)[:3, 3]
                print(
                    f"[path_interpolation] phase={_phase_text(phase)} direct waypoint "
                    f"start=({start_pos[0]:.4f}, {start_pos[1]:.4f}, {start_pos[2]:.4f}) "
                    f"final=({final_pos[0]:.4f}, {final_pos[1]:.4f}, {final_pos[2]:.4f}) "
                    f"count={len(waypoints)} spacing={config.tcp_waypoint_spacing_m:.4f}m "
                    f"path_length={path_length_m:.5f}m",
                    flush=True,
                )
            clear_solver_target_joint(reset_nominal=True)
            return {
                "name": "direct",
                "waypoints": [np.asarray(waypoint, dtype=np.float32) for waypoint in waypoints],
                "path_length_m": float(path_length_m),
                "index": 0,
                "score": 0.0,
                "max_penalty": float("nan"),
                "mean_penalty": float("nan"),
            }

        q_start = solver.get_current_q()
        best = None
        failures = []
        path_candidates = []
        if bool(getattr(config, "tcp_path_include_rrt_like_candidates", False)):
            path_candidates.extend(build_rrt_like_tcp_path_candidates(start_transform, final_transform, phase))
        path_candidates.extend(build_tcp_path_candidates(start_transform, final_transform, phase))
        if bool(config.path_planning_debug_print):
            start_pos = np.asarray(start_transform, dtype=np.float32)[:3, 3]
            final_pos = np.asarray(final_transform, dtype=np.float32)[:3, 3]
            print(
                f"[path_planning] start phase={_phase_text(phase)} "
                f"start=({start_pos[0]:.4f}, {start_pos[1]:.4f}, {start_pos[2]:.4f}) "
                f"final=({final_pos[0]:.4f}, {final_pos[1]:.4f}, {final_pos[2]:.4f}) "
                f"candidates={len(path_candidates)} waypoint_spacing={config.tcp_waypoint_spacing_m:.4f}m",
                flush=True,
            )

        for name, waypoints in path_candidates:
            validation = validate_tcp_waypoint_path(
                phase=phase,
                candidate_name=name,
                waypoints=waypoints,
                q_start=q_start,
                collision_checker=collision_checker,
                position_weights=position_weights,
                orientation_weight=orientation_weight,
                max_delta_q=max_delta_q,
            )
            if validation is None or not bool(validation.get("ok", False)):
                # Hard failures are discarded. Soft collision risk is handled
                # by scoring, so safe-but-close paths can still compete.
                if validation is not None:
                    failures.append((name, validation))
                continue

            path_length_m = compute_tcp_waypoint_path_length_m(start_transform, waypoints)
            if not bool(validation.get("path_safe", True)):
                validation["max_penalty"] = float(validation["max_penalty"]) * 1.10
                validation["mean_penalty"] = float(validation["mean_penalty"]) * 1.15

            path_length_score = float(config.tcp_path_length_score_weight) * (
                path_length_m / max(float(config.tcp_path_length_score_unit_m), 1e-8)
            )
            clearance_reward = float(config.tcp_path_clearance_reward_weight) * max(
                0.0,
                float(config.collision_tuning.collision_validity_tolerance) - float(validation["mean_penalty"]),
            )
            min_soft_margin_m = float(validation.get("min_soft_margin_m", float("inf")))
            soft_clearance_target_m = float(config.tcp_path_soft_clearance_target_m)
            soft_clearance_shortfall = max(0.0, soft_clearance_target_m - min_soft_margin_m)
            soft_clearance_reward = float(config.tcp_path_soft_clearance_reward_weight) * min(
                max(0.0, min_soft_margin_m),
                soft_clearance_target_m,
            ) / max(soft_clearance_target_m, 1e-8)
            soft_clearance_shortfall_cost = (
                float(config.tcp_path_soft_clearance_shortfall_weight)
                * soft_clearance_shortfall
                / max(soft_clearance_target_m, 1e-8)
            )
            score = (
                float(path_length_score)
                + float(config.tcp_path_max_penalty_weight) * float(validation["max_penalty"])
                + float(config.tcp_path_mean_penalty_weight) * float(validation["mean_penalty"])
                + float(soft_clearance_shortfall_cost)
                - float(clearance_reward)
                - float(soft_clearance_reward)
            )

            candidate = {
                "name": name,
                "waypoints": [np.asarray(waypoint, dtype=np.float32) for waypoint in waypoints],
                "path_length_m": float(path_length_m),
                "index": 0,
                "score": float(score),
                "max_penalty": float(validation["max_penalty"]),
                "mean_penalty": float(validation["mean_penalty"]),
                "min_hard_margin_m": float(validation.get("min_hard_margin_m", float("nan"))),
                "min_soft_margin_m": float(min_soft_margin_m),
                "soft_clearance_shortfall_cost": float(soft_clearance_shortfall_cost),
                "soft_clearance_reward": float(soft_clearance_reward),
                "clearance_reward": float(clearance_reward),
            }
            if bool(config.path_planning_debug_print):
                print(
                    f"[path_planning] candidate_ok phase={_phase_text(phase)} candidate={name} "
                    f"path_length={path_length_m:.5f}m score={score:.5f} "
                    f"max_penalty={float(validation['max_penalty']):.5f} "
                    f"mean_penalty={float(validation['mean_penalty']):.5f} "
                    f"soft_margin={min_soft_margin_m:.5f}m",
                    flush=True,
                )
            if best is None or candidate["score"] < best["score"]:
                best = candidate

        clear_solver_target_joint(reset_nominal=True)
        if bool(config.path_planning_debug_print):
            if best is None:
                print(
                    f"[path_planning] no valid path phase={_phase_text(phase)} "
                    f"failed_candidates={len(failures)}/{len(path_candidates)} using direct fallback",
                    flush=True,
                )
            else:
                print(
                    f"[path_planning] selected phase={_phase_text(phase)} candidate={best['name']} "
                    f"count={len(best['waypoints'])} path_length={best['path_length_m']:.5f}m "
                    f"score={best['score']:.5f}",
                    flush=True,
                )
        if best is None:
            fallback_waypoints = build_cartesian_waypoint_path(
                start_transform,
                final_transform,
                waypoint_spacing_m=config.tcp_waypoint_spacing_m,
                orientation_progress_exponent=config.tcp_path_orientation_progress_exponent,
            )
            fallback_length_m = compute_tcp_waypoint_path_length_m(start_transform, fallback_waypoints)
            return {
                "name": "direct_fallback",
                "waypoints": [np.asarray(waypoint, dtype=np.float32) for waypoint in fallback_waypoints],
                "path_length_m": float(fallback_length_m),
                "index": 0,
                "score": float("inf"),
                "max_penalty": float("nan"),
                "mean_penalty": float("nan"),
            }
        return best

    # 闃舵鏀舵暃涓庡け璐ョ姸鎬併€俬old_counter 琛ㄧず杩炵画婊¤冻璇樊闃堝€肩殑鎺у埗鍛ㄦ湡鏁帮紝
    hold_counter = 0
    converged = False
    failure_reason = None
    final_pos_err = float("inf")
    final_ori_err_deg = float("inf")

    viewer_ctx = None
    mode_label = "initializing"
    mppi_calls = 0

    # 鐘舵€佹満浠?PREGRASP_ALIGN 寮€濮嬨€俿tage_step 鏄綋鍓嶉樁娈靛唴閮ㄨ鏁帮紝
    phase_name = GraspPhase.PREGRASP_ALIGN.value
    stage_step = 0

    hold_q = None
    gripper_close_target_aperture = None
    gripper_open_target_aperture = None

    active_target_pos = pregrasp_target_pos
    active_target_rot6d = pregrasp_target_rot6d
    active_target_transform = pregrasp_target_transform

    pregrasp_start_transform = None
    pregrasp_progress = 0.0
    descent_start_transform = None
    descent_command_transform = None
    descent_progress = 0.0
    lift_start_transform = None
    lift_target_transform = None
    lift_progress = 0.0
    current_base_anchor_xyz = np.zeros(3, dtype=np.float32)
    base_shift_reason = ""
    base_shift_start_transform = None
    base_shift_total_delta = np.zeros(3, dtype=np.float32)
    base_shift_applied_delta = np.zeros(3, dtype=np.float32)
    base_shift_progress = 0.0
    preplace_start_transform = None
    preplace_target_transform = None
    place_start_transform = None
    place_target_transform = None
    place_progress = 0.0
    post_release_lift_start_transform = None
    post_release_lift_target_transform = None
    post_release_lift_progress = 0.0
    preplace_body_transform = None
    place_body_transform = None
    pregrasp_tcp_path = None
    descent_tcp_path = None
    lift_tcp_path = None
    preplace_tcp_path = None
    place_tcp_path = None
    post_release_lift_tcp_path = None
    place_release_status = {
        "ready": False,
        "object_xy_err": float("inf"),
        "tcp_z_err": float("inf"),
        "collision_penalty": float("inf"),
        "collision_safe": False,
    }

    attached_body = None
    released_body_after_place = False
    pregrasp_plateau_counter = 0
    previous_pregrasp_pos_err = None

    trajectory_recorder = None
    trajectory_output_path = None
    saved_trajectory_path = None
    tracking_csv_path = None
    tracking_plot_path = None
    pregrasp_cost_plot_path = None
    summary_path = None
    interrupted = False
    final_result = None
    debug: dict = {"selected_source": "initializing"}
    previous_sigterm_handler = None

    def _request_interrupt(signum=None, frame=None) -> None:
        nonlocal interrupted, failure_reason
        interrupted = True
        if failure_reason is None:
            failure_reason = "interrupted"

    def _capture_final_frame() -> None:
        if trajectory_recorder is None:
            return
        try:
            final_debug = dict(debug) if isinstance(debug, dict) else {}
            final_debug["_command_target_transform"] = active_target_transform
            final_debug["selected_source"] = final_debug.get("selected_source", "final")
            trajectory_recorder.capture(
                data=solver.data,
                phase_name=phase_name,
                mode_label=f"{mode_label}:final",
                mppi_calls=mppi_calls,
                pos_err=final_pos_err,
                ori_err_deg=final_ori_err_deg,
                debug=annotate_debug(final_debug),
                force=True,
            )
        except Exception as exc:
            print(f"[result] warning=failed_to_capture_final_frame error={exc}", flush=True)

    def _write_multi_object_summary(saved_path, final_pos_err_value: float, final_ori_err_value: float) -> None:
        nonlocal summary_path
        if not multi_task_enabled:
            return
        if not completed_task_summaries or completed_task_summaries[-1].get("object_body_name") != active_object_body_name():
            completed_task_summaries.append(
                {
                    "task_index": int(current_task_index),
                    "object_body_name": active_object_body_name(),
                    "final_phase": str(phase_name),
                    "final_pos_err": float(final_pos_err_value),
                    "final_ori_err_deg": float(final_ori_err_value),
                    "place_body_position": active_place_body_position(),
                    "interrupted": bool(interrupted),
                }
            )
        summary_path = saved_path.parent / "multi_object_summary.json"
        summary_payload = {
            "converged": bool(converged),
            "interrupted": bool(interrupted),
            "failure_reason": failure_reason,
            "trajectory_path": str(saved_path),
            "state_snapshot_xmls": list(state_snapshot_paths),
            "tasks": completed_task_summaries,
        }
        summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        print(f"[result] multi_object_summary={summary_path}", flush=True)

    def _save_recording(final_pos_err_value: float, final_ori_err_value: float) -> None:
        nonlocal saved_trajectory_path, tracking_csv_path, tracking_plot_path, pregrasp_cost_plot_path
        if trajectory_recorder is None:
            return
        if saved_trajectory_path is not None:
            return
        _capture_final_frame()
        saved_path = trajectory_recorder.save()
        saved_trajectory_path = saved_path
        tracking_csv_path = saved_path.with_suffix(".csv")
        try:
            tracking_plot_path = generate_mppi_tracking_plot(tracking_csv_path)
            pregrasp_cost_plot_path = generate_pregrasp_cost_plot(tracking_csv_path)
        except Exception as exc:
            print(f"[result] warning=failed_to_generate_tracking_plots error={exc}", flush=True)
        print(f"[result] trajectory_path={saved_path}", flush=True)
        print(f"[result] tracking_csv={tracking_csv_path}", flush=True)
        if tracking_plot_path is not None:
            print(f"[result] tracking_plot={tracking_plot_path}", flush=True)
        if pregrasp_cost_plot_path is not None:
            print(f"[result] pregrasp_cost_plot={pregrasp_cost_plot_path}", flush=True)
        _write_multi_object_summary(saved_path, final_pos_err_value, final_ori_err_value)

    def _format_float_sequence(values) -> str:
        return " ".join(f"{float(value):.9g}" for value in np.asarray(values, dtype=np.float64).ravel())

    def _save_current_state_xml_snapshot(reason: str) -> str | None:
        if trajectory_output_path is None:
            return None
        try:
            snapshot_dir = trajectory_output_path.parent
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            object_name = (active_object_body_name() or "object").replace(" ", "_")
            snapshot_path = snapshot_dir / f"scene_after_task_{current_task_index + 1:02d}_{object_name}.xml"
            mujoco.mj_saveLastXML(str(snapshot_path), solver.model)

            tree = ET.parse(snapshot_path)
            root = tree.getroot()
            keyframe = root.find("keyframe")
            if keyframe is None:
                keyframe = ET.SubElement(root, "keyframe")
            ET.SubElement(
                keyframe,
                "key",
                name=f"after_task_{current_task_index + 1:02d}_{object_name}",
                time=f"{float(solver.data.time):.9g}",
                qpos=_format_float_sequence(solver.data.qpos),
                qvel=_format_float_sequence(solver.data.qvel),
                ctrl=_format_float_sequence(solver.data.ctrl),
            )
            root.append(
                ET.Comment(
                    f"State snapshot saved after {reason}; load keyframe "
                    f"after_task_{current_task_index + 1:02d}_{object_name} to restore qpos/qvel/ctrl."
                )
            )
            ET.indent(tree, space="  ")
            tree.write(snapshot_path, encoding="utf-8", xml_declaration=True)
            state_snapshot_paths.append(str(snapshot_path))
            print(
                f"[snapshot] task_index={current_task_index} object={object_name} "
                f"reason={reason} xml={snapshot_path}",
                flush=True,
            )
            return str(snapshot_path)
        except Exception as exc:
            print(f"[snapshot] warning=failed_to_save_state_xml reason={reason} error={exc}", flush=True)
            return None

    if hasattr(signal, "SIGTERM"):
        previous_sigterm_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _request_interrupt)

    try:
        if config.record_trajectory:
            trajectory_output_path = build_trajectory_output_path(
                scene_path=config.scene_path,
                trajectory_dir=config.trajectory_dir,
                trajectory_path=config.trajectory_path,
            )
            trajectory_recorder = TrajectoryRecorder(
                scene_path=config.scene_path,
                output_path=trajectory_output_path,
                playback_fps=config.playback_fps,
                model=solver.model,
                tcp_body_name=config.tcp_body_name,
            )

        if config.headless:
            render_callback = None
            viewer_ctx = None
        else:
            from mujoco import viewer as mj_viewer

            viewer_ctx = mj_viewer.launch_passive(solver.model, solver.data)
            set_viewer_overlay(viewer_ctx, phase_name, mode_label, mppi_calls, None, None)

            def render_callback():
                set_viewer_overlay(viewer_ctx, phase_name, mode_label, mppi_calls, final_pos_err, final_ori_err_deg)
                viewer_ctx.sync()

        if viewer_ctx is None:
            viewer_guard = lambda: True
        else:
            viewer_guard = viewer_ctx.is_running

        initial_pick_anchor = task_pick_anchor(current_task)
        if (
            multi_task_enabled
            and initial_pick_anchor is not None
            and float(np.linalg.norm(initial_pick_anchor - current_base_anchor_xyz)) > 1e-6
        ):
            started, delta = start_base_shift_to_anchor(
                GraspPhase.BASE_SHIFT_TO_PICK.value,
                initial_pick_anchor,
                np.zeros(3, dtype=np.float32),
                reason="initial_pick_anchor",
            )
            if started:
                active_target_transform = solver.get_current_tcp_transform()
                active_target_pos, active_target_rot6d = transform_to_pos_rot6d(active_target_transform)
                mode_label = "base_shift_to_pick:initializing"
                print(
                    f"[state] phase={_phase_text(GraspPhase.BASE_SHIFT_TO_PICK.value)} "
                    f"reason=initial_pick_anchor target_anchor={tuple(float(v) for v in initial_pick_anchor)} "
                    f"delta={tuple(float(v) for v in delta)} "
                    f"duration={float(config.base_shift_duration_s):.2f}s",
                    flush=True,
                )
        elif phase_name == GraspPhase.PREGRASP_ALIGN.value:
            refresh_active_task_grasp_targets_once("initial_start_pregrasp", update_solver_target=True)

        tcp_transform_init = solver.get_current_tcp_transform()
        tcp_pos_init, tcp_rot6d_init = transform_to_pos_rot6d(tcp_transform_init)
        final_pos_err = float(np.linalg.norm(tcp_pos_init - active_target_pos))
        final_ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d_init[None, :], active_target_rot6d)[0]))
        if trajectory_recorder is not None:
            debug["_command_target_transform"] = active_target_transform
            trajectory_recorder.capture(
                data=solver.data,
                phase_name=phase_name,
                mode_label=mode_label,
                mppi_calls=mppi_calls,
                pos_err=final_pos_err,
                ori_err_deg=final_ori_err_deg,
                debug=annotate_debug(debug),
            )

        step = 0

        while True:
            if interrupted:
                break
            if not viewer_guard():
                break

            loop_start = time.time()
            q_current = solver.get_current_q()
            stage_step += 1

            tcp_transform_now = solver.get_current_tcp_transform()
            tcp_pos_now, tcp_rot6d_now = transform_to_pos_rot6d(tcp_transform_now)
            if phase_name in {
                GraspPhase.GRIPPER_OPEN.value,
                GraspPhase.DESCENT_TO_GRASP.value,
            }:
                refresh_dynamic_grasp_targets()
                if phase_name == GraspPhase.DESCENT_TO_GRASP.value:
                    active_target_pos = grasp_target_pos
                    active_target_rot6d = grasp_target_rot6d
                    active_target_transform = grasp_target_transform
            current_pos_err = float(np.linalg.norm(tcp_pos_now - active_target_pos))
            current_ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d_now[None, :], active_target_rot6d)[0]))

            use_pregrasp_local_pose_refine = (
                phase_name == GraspPhase.PREGRASP_ALIGN.value
                and current_pos_err < float(config.pregrasp_local_refine_pos_threshold_m)
                and current_ori_err_deg < float(config.pregrasp_local_refine_ori_threshold_deg)
            )

            def solve_cartesian_pose_step(
                *,
                target_transform: np.ndarray,
                local_pos_threshold: float,
                local_ori_threshold_deg: float,
                position_weights: tuple[float, float, float],
                orientation_weight: float,
                max_delta_q: float,
                collision_weight: float,
                collision_checker,
                mode_prefix: str,
                allow_local_refine: bool = True,
            ):
                set_solver_target_transform(target_transform, update_target_joint=False)
                command_target_pos, command_target_rot6d = transform_to_pos_rot6d(target_transform)
                command_pos_err = float(np.linalg.norm(tcp_pos_now - command_target_pos))
                command_ori_err_deg = float(
                    np.degrees(orientation_error(tcp_rot6d_now[None, :], command_target_rot6d)[0])
                )
                final_target_pos_err = float(np.linalg.norm(command_target_pos - active_target_pos))
                final_target_ori_err_deg = float(
                    np.degrees(orientation_error(command_target_rot6d[None, :], active_target_rot6d)[0])
                )
                if (
                    allow_local_refine
                    and command_pos_err < local_pos_threshold
                    and command_ori_err_deg < local_ori_threshold_deg
                    and (
                        mode_prefix != GraspPhase.PREGRASP_ALIGN.value
                        or (
                            final_target_pos_err < local_pos_threshold
                            and final_target_ori_err_deg < local_ori_threshold_deg
                        )
                    )
                ):
                    if solver.predictor_mode == "mujoco":
                        q_ik = solver.solve_model_pose_target_q(
                            q_init=q_current,
                            nominal_q=q_current,
                            num_steps=config.cartesian_model_refine_steps,
                            position_weights=position_weights,
                            orientation_weight=orientation_weight,
                            damping=config.cartesian_model_refine_damping,
                            max_delta_q=max_delta_q,
                            nullspace_gain=0.0,
                        )
                    else:
                        q_ik = solver.solve_local_pose_target_q(
                            q_init=q_current,
                            num_steps=config.cartesian_local_refine_steps,
                            position_weights=position_weights,
                            orientation_weight=orientation_weight,
                            damping=config.cartesian_local_refine_damping,
                            max_delta_q=max_delta_q,
                            collision_checker=collision_checker,
                            collision_weight=collision_weight,
                        )
                    ik_metrics = solver.joint_motion_collision_metrics(
                        q_current,
                        q_ik,
                        collision_checker=collision_checker,
                    )
                    if (
                        float(np.linalg.norm(q_ik - q_current)) > float(config.local_refine_min_joint_delta_norm)
                        and bool(ik_metrics["is_path_safe"])
                    ):
                        return q_ik, {
                            "best_cost": np.nan,
                            "selected_source": "local_pose_refine",
                            "command_pos_err": float(command_pos_err),
                            "command_ori_err_deg": float(command_ori_err_deg),
                            "path_collision_max": float(ik_metrics["max_penalty"]),
                            "path_collision_mean": float(ik_metrics["mean_penalty"]),
                            "path_collision_limit": float(ik_metrics["penalty_limit"]),
                            "path_collision_safe": bool(ik_metrics["is_path_safe"]),
                            "collision_safety_cost": float(ik_metrics["max_penalty"]),
                        }, f"{mode_prefix}:cartesian_local_refine", False
                q_mppi, mppi_debug = solver.plan_next_joint_target(
                    q_current,
                    **stage_mppi_params(mode_prefix),
                )
                mppi_debug["command_pos_err"] = float(command_pos_err)
                mppi_debug["command_ori_err_deg"] = float(command_ori_err_deg)
                return (
                    q_mppi,
                    mppi_debug,
                    f"{mode_prefix}:cartesian_{format_phase_mode(mode_prefix, mppi_debug).split(':', 1)[-1]}",
                    True,
                )

            def make_tcp_path_fallback_state(phase: str, reason: str = "no_valid_path") -> dict:
                if bool(config.path_planning_debug_print):
                    print(
                        f"[path_planning] phase={_phase_text(phase)} fallback direct reason={reason}",
                        flush=True,
                    )
                return {
                    "name": "fallback_direct",
                    "waypoints": [],
                    "index": 0,
                    "planning_failed": True,
                    "fallback_reason": str(reason),
                }

            def current_tcp_path_target(path_state):
                if path_state is None or not path_state.get("waypoints"):
                    return None, 0.0, None
                waypoints = path_state["waypoints"]
                waypoint_count = len(waypoints)
                index = min(int(path_state.get("index", 0)), waypoint_count - 1)
                lookahead_count = max(0, int(getattr(config, "tcp_waypoint_lookahead_count", 0)))
                reached_waypoint = False
                waypoint_pos_err = float("inf")
                waypoint_ori_err_deg = float("inf")
                reached_index = index
                for candidate_index in range(index, min(waypoint_count - 1, index + lookahead_count) + 1):
                    waypoint = waypoints[candidate_index]
                    waypoint_pos, waypoint_rot6d = transform_to_pos_rot6d(waypoint)
                    candidate_pos_err = float(np.linalg.norm(tcp_pos_now - waypoint_pos))
                    candidate_ori_err_deg = float(
                        np.degrees(orientation_error(tcp_rot6d_now[None, :], waypoint_rot6d)[0])
                    )
                    if candidate_index == index:
                        waypoint_pos_err = candidate_pos_err
                        waypoint_ori_err_deg = candidate_ori_err_deg
                    is_final = candidate_index >= waypoint_count - 1
                    pos_tol = (
                        float(config.tcp_waypoint_final_advance_tolerance_m)
                        if is_final
                        else float(config.tcp_waypoint_advance_tolerance_m)
                    )
                    ori_tol = (
                        float(config.tcp_waypoint_final_advance_ori_tolerance_deg)
                        if is_final
                        else float(config.tcp_waypoint_advance_ori_tolerance_deg)
                    )
                    if candidate_pos_err <= pos_tol and candidate_ori_err_deg <= ori_tol:
                        reached_waypoint = True
                        reached_index = candidate_index
                if reached_waypoint and reached_index < waypoint_count - 1:
                    path_state["index"] = reached_index + 1
                active_index = min(int(path_state.get("index", index)), waypoint_count - 1)
                if reached_waypoint and reached_index >= waypoint_count - 1:
                    progress = 1.0
                else:
                    progress = float(active_index + 1) / float(waypoint_count)
                active_waypoint = waypoints[active_index]
                return active_waypoint, progress, {
                    "name": path_state.get("name", "tcp_path"),
                    "index": int(index),
                    "count": int(waypoint_count),
                    "waypoint_pos_err": waypoint_pos_err,
                    "waypoint_ori_err_deg": waypoint_ori_err_deg,
                    "waypoint_reached": reached_waypoint,
                    "path_max_penalty": float(path_state.get("max_penalty", 0.0)),
                    "path_mean_penalty": float(path_state.get("mean_penalty", 0.0)),
                }

            if phase_name == GraspPhase.PREGRASP_ALIGN.value:
                if stage_step > config.max_steps:
                    failure_reason = "pregrasp_align_timeout"
                    break

                if pregrasp_start_transform is None:
                    pregrasp_start_transform = solver.get_current_tcp_transform()
                if pregrasp_tcp_path is None:
                    pregrasp_tcp_path = plan_tcp_waypoint_path(
                        phase=phase_name,
                        start_transform=pregrasp_start_transform,
                        final_transform=pregrasp_target_transform,
                        collision_checker=solver.collision_checker,
                        position_weights=config.pregrasp_position_weights,
                        orientation_weight=config.pregrasp_orientation_weight,
                        max_delta_q=config.pregrasp_max_delta_q,
                    )
                    if pregrasp_tcp_path is None:
                        pregrasp_tcp_path = make_tcp_path_fallback_state(phase_name)

                pregrasp_command_transform, pregrasp_progress, path_debug = current_tcp_path_target(pregrasp_tcp_path)
                if pregrasp_command_transform is None:
                    pregrasp_command_transform = pregrasp_target_transform
                    pregrasp_progress = 1.0

                if path_debug is not None or not use_pregrasp_local_pose_refine:
                    q_next, debug, mode_label, used_mppi = solve_cartesian_pose_step(
                        target_transform=pregrasp_command_transform,
                        local_pos_threshold=config.pregrasp_local_refine_pos_threshold_m,
                        local_ori_threshold_deg=config.pregrasp_local_refine_ori_threshold_deg,
                        position_weights=config.pregrasp_position_weights,
                        orientation_weight=config.pregrasp_orientation_weight,
                        max_delta_q=config.pregrasp_max_delta_q,
                        collision_weight=config.pregrasp_collision_weight,
                        collision_checker=solver.collision_checker,
                        mode_prefix=phase_name,
                        allow_local_refine=(
                            bool(config.pregrasp_allow_local_refine_with_waypoints)
                            or path_debug is None
                        ),
                    )
                    debug["_command_target_transform"] = pregrasp_command_transform
                    if path_debug is not None:
                        debug.update(path_debug)
                        debug["pregrasp_progress"] = float(pregrasp_progress)
                        mode_label = mode_label.replace("cartesian_", f"{path_debug['name']}_")
                    if used_mppi:
                        mppi_calls += 1
                else:
                    if solver.predictor_mode == "mujoco":
                        q_ik = solver.solve_model_pose_target_q(
                            q_init=q_current,
                            nominal_q=q_current,
                            num_steps=config.pregrasp_local_refine_model_steps,
                            position_weights=config.pregrasp_local_refine_position_weights,
                            orientation_weight=config.pregrasp_local_refine_orientation_weight,
                            damping=config.pregrasp_local_refine_damping,
                            max_delta_q=config.pregrasp_local_refine_max_delta_q,
                            nullspace_gain=0.0,
                        )
                    else:
                        q_ik = solver.solve_local_pose_target_q(
                            q_init=q_current,
                            num_steps=config.pregrasp_local_refine_local_steps,
                            position_weights=config.pregrasp_local_refine_position_weights,
                            orientation_weight=config.pregrasp_local_refine_orientation_weight,
                            damping=config.pregrasp_local_refine_damping,
                            max_delta_q=config.pregrasp_local_refine_max_delta_q,
                            collision_checker=solver.collision_checker,
                            collision_weight=config.pregrasp_local_refine_collision_weight,
                        )
                    ik_metrics = solver.joint_motion_collision_metrics(
                        q_current,
                        q_ik,
                        collision_checker=solver.collision_checker,
                    )
                    if (
                        float(np.linalg.norm(q_ik - q_current)) > float(config.local_refine_min_joint_delta_norm)
                        and bool(ik_metrics["is_path_safe"])
                    ):
                        q_next = q_ik
                        debug = {
                            "best_cost": np.nan,
                            "selected_source": "local_pose_refine",
                            "path_collision_max": float(ik_metrics["max_penalty"]),
                            "path_collision_mean": float(ik_metrics["mean_penalty"]),
                            "path_collision_limit": float(ik_metrics["penalty_limit"]),
                            "path_collision_safe": bool(ik_metrics["is_path_safe"]),
                            "collision_safety_cost": float(ik_metrics["max_penalty"]),
                        }
                        debug["_command_target_transform"] = pregrasp_command_transform
                        mode_label = f"{phase_name}:local_pose_refine"
                    else:
                        q_next, debug = solver.plan_next_joint_target(
                            q_current,
                            **stage_mppi_params(phase_name),
                        )
                        debug["_command_target_transform"] = pregrasp_command_transform
                        mppi_calls += 1
                        mode_label = format_phase_mode(phase_name, debug)

                q_cmd = filter_joint_command(phase_name, q_next, q_current, debug)
                if bool(config.pregrasp_debug_print) and (
                    stage_step % max(1, int(config.pregrasp_debug_every)) == 0
                ):
                    command_target_pos, command_target_rot6d = transform_to_pos_rot6d(pregrasp_command_transform)
                    command_pos_err = float(np.linalg.norm(tcp_pos_now - command_target_pos))
                    command_ori_err_deg = float(
                        np.degrees(orientation_error(tcp_rot6d_now[None, :], command_target_rot6d)[0])
                    )
                    if path_debug is None:
                        waypoint_text = "none_final_pregrasp"
                        waypoint_err_text = "waypoint_error=-"
                        path_metric_text = "path_collision=-"
                    else:
                        waypoint_text = f"{int(path_debug['index']) + 1}/{int(path_debug['count'])}"
                        waypoint_err_text = (
                            f"waypoint_pos_err={float(path_debug['waypoint_pos_err']):.5f}m "
                            f"waypoint_ori_err={float(path_debug['waypoint_ori_err_deg']):.2f}deg "
                            f"waypoint_reached={bool(path_debug.get('waypoint_reached', False))}"
                        )
                        path_metric_text = (
                            f"path_max_penalty={float(path_debug['path_max_penalty']):.5f} "
                            f"path_mean_penalty={float(path_debug['path_mean_penalty']):.5f}"
                        )
                    q_delta = np.asarray(q_next, dtype=np.float32) - np.asarray(q_current, dtype=np.float32)
                    path_name = pregrasp_tcp_path.get("name", "none") if isinstance(pregrasp_tcp_path, dict) else "none"
                    print(
                        f"[pregrasp_debug] step={step:03d} stage_step={stage_step:03d} "
                        f"path={path_name} waypoint={waypoint_text} progress={pregrasp_progress:.3f} "
                        f"target_pos_err={current_pos_err:.5f} target_ori_err={current_ori_err_deg:.2f} "
                        f"command_pos_err={command_pos_err:.5f} command_ori_err={command_ori_err_deg:.2f} "
                        f"{waypoint_err_text} {path_metric_text} source={debug.get('selected_source', '-')} "
                        f"best_cost={_format_optional_float(debug.get('best_cost'))} "
                        f"delta_norm={float(np.linalg.norm(q_delta)):.5f} "
                        f"delta_max={float(np.max(np.abs(q_delta))):.5f} "
                        f"collision_safe={_format_debug_bool(debug.get('path_collision_safe'))} "
                        f"collision_max={_format_optional_float(debug.get('path_collision_max'))} "
                        f"mppi_calls={mppi_calls}",
                        flush=True,
                    )

                def step_callback():
                    enforce_body_attachment(solver, attached_body)
                    if trajectory_recorder is not None:
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )
                move_to_joint_target(
                    inner_loop,
                    target_q=q_cmd,
                    command_dt=config.pregrasp_command_dt,
                    render_callback=render_callback,
                    step_callback=step_callback,
                )
            elif phase_name == GraspPhase.GRIPPER_OPEN.value:
                if stage_step > config.gripper_open_max_steps:
                    failure_reason = "gripper_open_timeout"
                    break
                debug = {"best_cost": np.nan, "selected_source": "holding"}
                debug["_command_target_transform"] = active_target_transform
                mode_label = format_phase_mode(phase_name, debug)

                def step_callback():
                    enforce_body_attachment(solver, attached_body)
                    if trajectory_recorder is not None:
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )
                hold_arm_at_q(
                    inner_loop,
                    hold_q=hold_q,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: set_gripper_aperture(
                        gripper,
                        active_gripper_open_target_aperture()
                        if gripper_open_target_aperture is None
                        else gripper_open_target_aperture,
                    ),
                    step_callback=step_callback,
                )
            elif phase_name == GraspPhase.GRIPPER_CLOSE.value:
                if stage_step > config.gripper_close_max_steps:
                    failure_reason = "gripper_close_timeout"
                    break
                debug = {"best_cost": np.nan, "selected_source": "holding"}
                debug["_command_target_transform"] = active_target_transform
                mode_label = format_phase_mode(phase_name, debug)
                aperture_min, _ = gripper.get_aperture_limits()
                if gripper_close_target_aperture is None:
                    gripper_close_target_aperture = gripper.get_aperture()

                gripper_close_target_aperture = max(
                    aperture_min,
                    float(gripper_close_target_aperture) - float(config.gripper_close_aperture_step),
                )
                step_callback = None
                if trajectory_recorder is not None:
                    def step_callback():
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )
                hold_arm_at_q(
                    inner_loop,
                    hold_q=hold_q,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: set_gripper_aperture(gripper, gripper_close_target_aperture),
                    step_callback=step_callback,
                )
            elif phase_name == GraspPhase.DESCENT_TO_GRASP.value:
                if stage_step > config.descent_max_steps:
                    failure_reason = "descent_to_grasp_timeout"
                    break
                if descent_start_transform is None:
                    descent_start_transform = solver.get_current_tcp_transform()
                descent_tcp_path = None

                descent_command_transform, descent_progress, path_debug = current_tcp_path_target(descent_tcp_path)
                descent_start_transform = solver.get_current_tcp_transform()
                descent_command_transform, descent_progress = build_limited_cartesian_step_target(
                    start_transform=descent_start_transform,
                    final_transform=grasp_target_transform,
                    step_index=1,
                    cartesian_step_m=config.descent_cartesian_step_m,
                    limits=config.motion_limits,
                    command_dt=config.command_dt,
                )
                descent_collision_checker = solver.get_no_collision_checker()
                q_next, debug, mode_label, used_mppi = solve_cartesian_pose_step(
                    target_transform=descent_command_transform,
                    local_pos_threshold=config.descent_local_pos_threshold_m,
                    local_ori_threshold_deg=config.descent_local_ori_threshold_deg,
                    position_weights=config.descent_position_weights,
                    orientation_weight=config.descent_orientation_weight,
                    max_delta_q=config.descent_max_delta_q,
                    collision_weight=0.0,
                    collision_checker=descent_collision_checker,
                    mode_prefix=phase_name,
                    allow_local_refine=bool(config.descent_allow_local_refine_with_waypoints),
                )
                debug["_command_target_transform"] = descent_command_transform
                debug.update(
                    {
                        "name": "dynamic_direct",
                        "index": 1.0,
                        "count": 1.0,
                        "progress": float(descent_progress),
                    }
                )
                if descent_anchor_grasp_target_transform is not None:
                    debug["dynamic_target_anchor_offset_m"] = float(
                        np.linalg.norm(
                            np.asarray(grasp_target_transform[:3, 3], dtype=np.float32)
                            - np.asarray(descent_anchor_grasp_target_transform[:3, 3], dtype=np.float32)
                        )
                    )
                raw_descent_pos_err, raw_descent_ori_err_deg = descent_raw_observed_error()
                debug["descent_raw_observed_pos_err"] = float(raw_descent_pos_err)
                debug["descent_raw_observed_ori_err_deg"] = float(raw_descent_ori_err_deg)
                grasp_geometry = descent_grasp_geometry_ready()
                debug["grasp_geometry_ready"] = float(bool(grasp_geometry.get("ready", False)))
                debug["grasp_geometry_available"] = float(bool(grasp_geometry.get("available", False)))
                debug["grasp_geometry_lateral_err_m"] = float(grasp_geometry.get("lateral_err_m", float("inf")))
                debug["grasp_geometry_lateral_tol_m"] = float(grasp_geometry.get("lateral_tol_m", float("inf")))
                debug["grasp_geometry_plane_err_m"] = float(grasp_geometry.get("plane_err_m", float("inf")))
                debug["grasp_geometry_plane_tol_m"] = float(grasp_geometry.get("plane_tol_m", float("inf")))
                debug["grasp_geometry_ori_err_deg"] = float(grasp_geometry.get("ori_err_deg", float("inf")))
                debug["grasp_geometry_ori_tol_deg"] = float(grasp_geometry.get("ori_tol_deg", float("inf")))
                mode_label = mode_label.replace("cartesian_", "dynamic_direct_")
                if used_mppi:
                    mppi_calls += 1
                q_cmd = filter_joint_command(phase_name, q_next, q_current, debug)
                step_callback = None
                if trajectory_recorder is not None:
                    def step_callback():
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )
                move_to_joint_target(
                    inner_loop,
                    target_q=q_cmd,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: open_gripper(gripper),
                    step_callback=step_callback,
                )
            elif phase_name == GraspPhase.LIFT_AFTER_GRASP.value:
                if stage_step > config.lift_max_steps:
                    failure_reason = "lift_after_grasp_timeout"
                    break
                if lift_start_transform is None:
                    lift_start_transform = solver.get_current_tcp_transform()
                if lift_target_transform is None:
                    lift_target_transform = lift_start_transform.copy()
                    lift_target_transform[:3, 3] += np.asarray(
                        [0.0, 0.0, float(config.lift_height_m)], dtype=np.float32
                    )
                if lift_tcp_path is None:
                    lift_tcp_path = plan_tcp_waypoint_path(
                        phase=phase_name,
                        start_transform=lift_start_transform,
                        final_transform=lift_target_transform,
                        collision_checker=solver.get_approach_collision_checker(),
                        position_weights=config.lift_position_weights,
                        orientation_weight=config.lift_orientation_weight,
                        max_delta_q=config.lift_max_delta_q,
                    )

                lift_command_transform, lift_progress, path_debug = current_tcp_path_target(lift_tcp_path)
                if lift_command_transform is None:
                    lift_command_transform, lift_progress = build_limited_cartesian_step_target(
                        start_transform=lift_start_transform,
                        final_transform=lift_target_transform,
                        step_index=stage_step,
                        cartesian_step_m=config.lift_cartesian_step_m,
                        limits=config.motion_limits,
                        command_dt=config.command_dt,
                    )
                lift_collision_checker = solver.get_approach_collision_checker()
                q_next, debug, mode_label, used_mppi = solve_cartesian_pose_step(
                    target_transform=lift_command_transform,
                    local_pos_threshold=config.lift_local_pos_threshold_m,
                    local_ori_threshold_deg=config.lift_local_ori_threshold_deg,
                    position_weights=config.lift_position_weights,
                    orientation_weight=config.lift_orientation_weight,
                    max_delta_q=config.lift_max_delta_q,
                    collision_weight=config.lift_collision_weight,
                    collision_checker=lift_collision_checker,
                    mode_prefix=phase_name,
                    allow_local_refine=bool(config.lift_allow_local_refine_with_waypoints) or path_debug is None,
                )
                debug["_command_target_transform"] = lift_command_transform
                if path_debug is not None:
                    debug.update(path_debug)
                    mode_label = mode_label.replace("cartesian_", f"{path_debug['name']}_")
                if used_mppi:
                    mppi_calls += 1
                q_cmd = filter_joint_command(phase_name, q_next, q_current, debug)

                def step_callback():
                    enforce_body_attachment(solver, attached_body)
                    if trajectory_recorder is not None:
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )
                move_to_joint_target(
                    inner_loop,
                    target_q=q_cmd,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: close_gripper(gripper),
                    step_callback=step_callback,
                )
            elif phase_name == GraspPhase.PREPLACE_ALIGN.value:
                if stage_step > config.place_max_steps:
                    failure_reason = "preplace_align_timeout"
                    break
                if preplace_target_transform is None:
                    failure_reason = "missing_preplace_target"
                    break
                if preplace_start_transform is None:
                    preplace_start_transform = solver.get_current_tcp_transform()
                if preplace_tcp_path is None:
                    preplace_tcp_path = plan_tcp_waypoint_path(
                        phase=phase_name,
                        start_transform=preplace_start_transform,
                        final_transform=preplace_target_transform,
                        collision_checker=solver.get_approach_collision_checker(),
                        position_weights=config.preplace_position_weights,
                        orientation_weight=config.preplace_orientation_weight,
                        max_delta_q=config.preplace_max_delta_q,
                    )

                place_collision_checker = solver.get_approach_collision_checker()
                preplace_command_transform, preplace_progress, path_debug = current_tcp_path_target(preplace_tcp_path)
                if preplace_command_transform is None:
                    preplace_command_transform = preplace_target_transform
                    preplace_progress = 1.0
                q_next, debug, mode_label, used_mppi = solve_cartesian_pose_step(
                    target_transform=preplace_command_transform,
                    local_pos_threshold=config.preplace_local_pos_threshold_m,
                    local_ori_threshold_deg=config.preplace_local_ori_threshold_deg,
                    position_weights=config.preplace_position_weights,
                    orientation_weight=config.preplace_orientation_weight,
                    max_delta_q=config.preplace_max_delta_q,
                    collision_weight=config.preplace_collision_weight,
                    collision_checker=place_collision_checker,
                    mode_prefix=phase_name,
                    allow_local_refine=bool(config.preplace_allow_local_refine_with_waypoints) or path_debug is None,
                )
                debug["_command_target_transform"] = preplace_command_transform
                if path_debug is not None:
                    debug.update(path_debug)
                    debug["preplace_progress"] = float(preplace_progress)
                    mode_label = mode_label.replace("cartesian_", f"{path_debug['name']}_")
                if used_mppi:
                    mppi_calls += 1
                q_cmd = filter_joint_command(phase_name, q_next, q_current, debug)

                def step_callback():
                    enforce_body_attachment(solver, attached_body)
                    if trajectory_recorder is not None:
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )
                move_to_joint_target(
                    inner_loop,
                    target_q=q_cmd,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: close_gripper(gripper),
                    step_callback=step_callback,
                )
            elif phase_name == GraspPhase.DESCENT_TO_PLACE.value:
                if stage_step > config.place_descent_max_steps:
                    failure_reason = "descent_to_place_timeout"
                    break
                if place_target_transform is None:
                    failure_reason = "missing_place_target"
                    break
                if place_start_transform is None:
                    place_start_transform = solver.get_current_tcp_transform()
                place_tcp_path = None
                place_command_transform, place_progress = build_limited_cartesian_step_target(
                    start_transform=place_start_transform,
                    final_transform=place_target_transform,
                    step_index=stage_step,
                    cartesian_step_m=config.place_cartesian_step_m,
                    limits=config.motion_limits,
                    command_dt=config.command_dt,
                )
                path_debug = None
                place_collision_checker = solver.get_approach_collision_checker()
                q_next, debug, mode_label, used_mppi = solve_cartesian_pose_step(
                    target_transform=place_command_transform,
                    local_pos_threshold=config.place_descent_local_pos_threshold_m,
                    local_ori_threshold_deg=config.place_descent_local_ori_threshold_deg,
                    position_weights=config.place_descent_position_weights,
                    orientation_weight=config.place_descent_orientation_weight,
                    max_delta_q=config.place_descent_max_delta_q,
                    collision_weight=config.place_descent_collision_weight,
                    collision_checker=place_collision_checker,
                    mode_prefix=phase_name,
                    allow_local_refine=bool(config.place_descent_allow_local_refine_with_waypoints) or path_debug is None,
                )
                debug["_command_target_transform"] = place_command_transform
                if path_debug is not None:
                    debug.update(path_debug)
                    mode_label = mode_label.replace("cartesian_", f"{path_debug['name']}_")
                if used_mppi:
                    mppi_calls += 1
                q_cmd = filter_joint_command(phase_name, q_next, q_current, debug)

                def step_callback():
                    enforce_body_attachment(solver, attached_body)
                    if trajectory_recorder is not None:
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )
                move_to_joint_target(
                    inner_loop,
                    target_q=q_cmd,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: close_gripper(gripper),
                    step_callback=step_callback,
                )
            elif phase_name == GraspPhase.GRIPPER_RELEASE.value:
                if stage_step > config.gripper_release_max_steps:
                    failure_reason = "gripper_release_timeout"
                    break
                debug = {"best_cost": np.nan, "selected_source": "holding"}
                debug["_command_target_transform"] = active_target_transform
                mode_label = format_phase_mode(phase_name, debug)
                _, aperture_max = gripper.get_aperture_limits()
                if gripper_close_target_aperture is None:
                    gripper_close_target_aperture = gripper.get_aperture()
                gripper_close_target_aperture = min(
                    aperture_max,
                    float(gripper_close_target_aperture) + float(config.gripper_release_aperture_step),
                )

                def step_callback():
                    if trajectory_recorder is not None:
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )
                hold_arm_at_q(
                    inner_loop,
                    hold_q=hold_q,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: set_gripper_aperture(gripper, gripper_close_target_aperture),
                    step_callback=step_callback,
                )
            elif phase_name == GraspPhase.POST_RELEASE_CLOSE.value:
                if stage_step > config.post_release_close_max_steps:
                    failure_reason = "post_release_close_timeout"
                    break
                debug = {"best_cost": np.nan, "selected_source": "holding"}
                debug["_command_target_transform"] = active_target_transform
                mode_label = format_phase_mode(phase_name, debug)
                aperture_min, _ = gripper.get_aperture_limits()
                if gripper_close_target_aperture is None:
                    gripper_close_target_aperture = gripper.get_aperture()
                gripper_close_target_aperture = max(
                    aperture_min,
                    float(gripper_close_target_aperture) - float(config.gripper_close_aperture_step),
                )

                def step_callback():
                    if trajectory_recorder is not None:
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )
                hold_arm_at_q(
                    inner_loop,
                    hold_q=hold_q,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: set_gripper_aperture(gripper, gripper_close_target_aperture),
                    step_callback=step_callback,
                )
            elif phase_name in {GraspPhase.BASE_SHIFT_TO_PLACE.value, GraspPhase.BASE_SHIFT_TO_PICK.value}:
                shift_done, debug = apply_base_shift_step()
                mode_label = f"{phase_name}:base_shift"
                if phase_name == GraspPhase.BASE_SHIFT_TO_PLACE.value and stage_step > max(
                    1, int(np.ceil(float(config.base_shift_duration_s) / max(float(config.command_dt), 1e-6))) + 2
                ):
                    failure_reason = "base_shift_to_place_timeout"
                    break
                if phase_name == GraspPhase.BASE_SHIFT_TO_PICK.value and stage_step > max(
                    1, int(np.ceil(float(config.base_shift_duration_s) / max(float(config.command_dt), 1e-6))) + 2
                ):
                    failure_reason = "base_shift_to_pick_timeout"
                    break
                q_hold = solver.get_current_q() if hold_q is None else hold_q

                def step_callback():
                    if attached_body is not None:
                        enforce_body_attachment(solver, attached_body)
                    if trajectory_recorder is not None:
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )

                hold_arm_at_q(
                    inner_loop,
                    hold_q=q_hold,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: close_gripper(gripper),
                    step_callback=step_callback,
                )
            elif phase_name == GraspPhase.POST_RELEASE_LIFT.value:
                if stage_step > config.post_release_lift_max_steps:
                    failure_reason = "post_release_lift_timeout"
                    break
                if post_release_lift_start_transform is None:
                    post_release_lift_start_transform = solver.get_current_tcp_transform()
                if post_release_lift_target_transform is None:
                    post_release_lift_target_transform = post_release_lift_start_transform.copy()
                    post_release_lift_target_transform[:3, 3] += np.asarray(
                        [0.0, 0.0, float(config.post_release_lift_height_m)], dtype=np.float32
                    )
                if post_release_lift_tcp_path is None:
                    post_release_lift_tcp_path = plan_tcp_waypoint_path(
                        phase=phase_name,
                        start_transform=post_release_lift_start_transform,
                        final_transform=post_release_lift_target_transform,
                        collision_checker=solver.get_approach_collision_checker(),
                        position_weights=config.lift_position_weights,
                        orientation_weight=config.lift_orientation_weight,
                        max_delta_q=config.lift_max_delta_q,
                    )

                lift_command_transform, post_release_lift_progress, path_debug = current_tcp_path_target(post_release_lift_tcp_path)
                if lift_command_transform is None:
                    lift_command_transform, post_release_lift_progress = build_limited_cartesian_step_target(
                        start_transform=post_release_lift_start_transform,
                        final_transform=post_release_lift_target_transform,
                        step_index=stage_step,
                        cartesian_step_m=config.lift_cartesian_step_m,
                        limits=config.motion_limits,
                        command_dt=config.command_dt,
                    )
                lift_collision_checker = solver.get_approach_collision_checker()
                q_next, debug, mode_label, used_mppi = solve_cartesian_pose_step(
                    target_transform=lift_command_transform,
                    local_pos_threshold=config.lift_local_pos_threshold_m,
                    local_ori_threshold_deg=config.lift_local_ori_threshold_deg,
                    position_weights=config.lift_position_weights,
                    orientation_weight=config.lift_orientation_weight,
                    max_delta_q=config.lift_max_delta_q,
                    collision_weight=config.lift_collision_weight,
                    collision_checker=lift_collision_checker,
                    mode_prefix=phase_name,
                    allow_local_refine=bool(config.lift_allow_local_refine_with_waypoints) or path_debug is None,
                )
                debug["_command_target_transform"] = lift_command_transform
                if path_debug is not None:
                    debug.update(path_debug)
                    debug["post_release_lift_progress"] = float(post_release_lift_progress)
                    mode_label = mode_label.replace("cartesian_", f"{path_debug['name']}_")
                if used_mppi:
                    mppi_calls += 1
                q_cmd = filter_joint_command(phase_name, q_next, q_current, debug)

                def step_callback():
                    if trajectory_recorder is not None:
                        tcp_transform = solver.get_current_tcp_transform()
                        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=float(np.linalg.norm(tcp_pos - active_target_pos)),
                            ori_err_deg=float(
                                np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0])
                            ),
                            debug=annotate_debug(debug),
                        )
                move_to_joint_target(
                    inner_loop,
                    target_q=q_cmd,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: close_gripper(gripper),
                    step_callback=step_callback,
                )
            elif phase_name == GraspPhase.RETURN_HOME.value:
                if stage_step > config.return_home_max_steps:
                    failure_reason = "return_home_timeout"
                    break
                debug = {"best_cost": np.nan, "selected_source": "joint_home"}
                debug["_command_target_transform"] = active_target_transform
                mode_label = "return_home:joint_home"

                def step_callback():
                    if trajectory_recorder is not None:
                        q_now, dq_now = inner_loop.get_joint_state()
                        joint_err = float(np.linalg.norm(np.asarray(q_now, dtype=np.float64) - home_q))
                        joint_speed = float(np.linalg.norm(dq_now))
                        trajectory_recorder.capture(
                            data=solver.data,
                            phase_name=phase_name,
                            mode_label=mode_label,
                            mppi_calls=mppi_calls,
                            pos_err=joint_err,
                            ori_err_deg=joint_speed,
                            debug=annotate_debug(debug),
                        )

                move_to_joint_target(
                    inner_loop,
                    target_q=home_q,
                    command_dt=config.command_dt,
                    render_callback=render_callback,
                    control_callback=lambda: open_gripper(gripper),
                    step_callback=step_callback,
                )
            else:
                raise ValueError(f"Unsupported phase '{phase_name}'.")

            # Refresh the real TCP state after each command_dt control segment.
            tcp_transform = solver.get_current_tcp_transform()
            tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
            final_pos_delta = active_target_pos - tcp_pos
            final_pos_err = float(np.linalg.norm(tcp_pos - active_target_pos))
            final_ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0]))
            if phase_name == GraspPhase.DESCENT_TO_PLACE.value:
                place_release_status = evaluate_place_release_ready(
                    tcp_transform=tcp_transform,
                    q_current_eval=solver.get_current_q(),
                    collision_checker=solver.get_approach_collision_checker(),
                )
            else:
                place_release_status = {
                    "ready": False,
                    "object_xy_err": float("inf"),
                    "tcp_z_err": float("inf"),
                    "collision_penalty": float("inf"),
                    "collision_safe": False,
                }

            # 鎵撳嵃鍒嗕袱绫伙細
            if step % max(1, config.print_every) == 0:
                if phase_name in GRIPPER_HOLD_PHASES:
                    aperture = gripper.get_aperture()
                    aperture_min, aperture_max = gripper.get_aperture_limits()
                    _, finger_dq = gripper.get_joint_state()
                    aperture_text = f"{aperture:.4f}/{aperture_max:.4f}"
                    if phase_name == GraspPhase.GRIPPER_OPEN.value and gripper_open_target_aperture is not None:
                        aperture_text = f"{aperture:.4f}/{gripper_open_target_aperture:.4f}"
                    if phase_name == GraspPhase.GRIPPER_CLOSE.value:
                        aperture_text = f"{aperture:.4f}/{aperture_min:.4f}"
                    print(
                        f"[sim] step={step:03d} phase={_phase_text(phase_name)} "
                        f"pos_err={final_pos_err:.5f}m ori_err={final_ori_err_deg:.2f}deg "
                        f"aperture={aperture_text} finger_speed={np.linalg.norm(finger_dq):.4f} "
                        f"mode={_mode_text(mode_label)} mppi_calls={mppi_calls}"
                    )
                else:
                    hold_status = f"{hold_counter}/{config.hold_steps}"
                    extra_status = []
                    if phase_name == GraspPhase.PREGRASP_ALIGN.value:
                        extra_status.append(f"pregrasp_progress={pregrasp_progress:.2f}")
                        extra_status.append(f"plateau_hold={pregrasp_plateau_counter}/{config.hold_steps}")
                    if phase_name == GraspPhase.DESCENT_TO_GRASP.value:
                        extra_status.append(f"descent_progress={descent_progress:.2f}")
                        raw_pos_err, raw_ori_err = descent_raw_observed_error()
                        if np.isfinite(raw_pos_err) and np.isfinite(raw_ori_err):
                            extra_status.append(f"raw_obs_err={raw_pos_err:.4f}m/{raw_ori_err:.1f}deg")
                        geometry = descent_grasp_geometry_ready()
                        if bool(geometry.get("available", False)):
                            extra_status.append(
                                "grasp_geom="
                                f"{geometry['lateral_err_m']:.4f}/{geometry['lateral_tol_m']:.4f}m,"
                                f"{geometry['plane_err_m']:.4f}/{geometry['plane_tol_m']:.4f}m,"
                                f"{geometry['ori_err_deg']:.1f}/{geometry['ori_tol_deg']:.1f}deg"
                            )
                    if phase_name == GraspPhase.LIFT_AFTER_GRASP.value:
                        extra_status.append(f"lift_progress={lift_progress:.2f}")
                    if phase_name in {
                        GraspPhase.BASE_SHIFT_TO_PLACE.value,
                        GraspPhase.BASE_SHIFT_TO_PICK.value,
                    }:
                        extra_status.append(f"base_shift_progress={base_shift_progress:.2f}")
                        extra_status.append(
                            "base_shift_delta="
                            f"({base_shift_applied_delta[0]:.3f},"
                            f"{base_shift_applied_delta[1]:.3f},"
                            f"{base_shift_applied_delta[2]:.3f})m"
                        )
                    if phase_name == GraspPhase.DESCENT_TO_PLACE.value:
                        extra_status.append(f"place_progress={place_progress:.2f}")
                        extra_status.append(
                            "object_xy_err="
                            f"{_format_optional_float(place_release_status.get('object_xy_err'), 'm')}"
                        )
                        extra_status.append(
                            "tcp_z_err="
                            f"{_format_optional_float(place_release_status.get('tcp_z_err'), 'm')}"
                        )
                        extra_status.append(
                            "collision_safe="
                            f"{bool(place_release_status.get('collision_safe', False))}"
                        )
                    extra_status_text = " " + " ".join(extra_status) if extra_status else ""
                    print(
                        f"[sim] step={step:03d} phase={_phase_text(phase_name)} "
                        f"pos_err={final_pos_err:.5f}m ori_err={final_ori_err_deg:.2f}deg "
                        f"best_cost={debug['best_cost']:.3f} hold={hold_status}{extra_status_text} "
                        f"mode={_mode_text(mode_label)} mppi_calls={mppi_calls}"
                    )

            if phase_name in POSE_TRACKING_PHASES:
                if phase_name == GraspPhase.PREGRASP_ALIGN.value and pregrasp_progress < 1.0 - 1e-6:
                    hold_counter = 0
                elif phase_name == GraspPhase.DESCENT_TO_GRASP.value:
                    if descent_grasp_ready(final_pos_err, final_ori_err_deg):
                        hold_counter += 1
                    else:
                        hold_counter = 0
                elif phase_name == GraspPhase.LIFT_AFTER_GRASP.value and lift_progress < 1.0 - 1e-6:
                    hold_counter = 0
                elif (
                    phase_name == GraspPhase.POST_RELEASE_LIFT.value
                    and post_release_lift_progress < 1.0 - 1e-6
                ):
                    hold_counter = 0
                elif phase_name in {
                    GraspPhase.BASE_SHIFT_TO_PLACE.value,
                    GraspPhase.BASE_SHIFT_TO_PICK.value,
                }:
                    if base_shift_progress >= 1.0 - 1e-6:
                        hold_counter += 1
                    else:
                        hold_counter = 0
                elif phase_name == GraspPhase.DESCENT_TO_PLACE.value:
                    if bool(place_release_status.get("ready", False)):
                        hold_counter += 1
                    else:
                        hold_counter = 0
                elif within_stage_tolerance(config, phase_name, final_pos_err, final_ori_err_deg):
                    hold_counter += 1
                else:
                    hold_counter = 0

                if hold_counter >= config.hold_steps:
                    hold_counter = 0
                    if phase_name == GraspPhase.PREGRASP_ALIGN.value:
                        phase_name = GraspPhase.GRIPPER_OPEN.value
                        stage_step = 0
                        hold_q = solver.get_current_q()
                        gripper_open_target_aperture = active_gripper_open_target_aperture()
                        descent_anchor_grasp_target_transform = None
                        active_target_pos = pregrasp_target_pos
                        active_target_rot6d = pregrasp_target_rot6d
                        active_target_transform = pregrasp_target_transform
                        pregrasp_plateau_counter = 0
                        previous_pregrasp_pos_err = None
                        mode_label = "gripper_open:holding"
                        print(
                            f"[state] phase={_phase_text(GraspPhase.GRIPPER_OPEN.value)} "
                            f"reason=pregrasp_reached pos_err={final_pos_err:.5f}m "
                            f"ori_err={final_ori_err_deg:.2f}deg "
                            f"open_target_aperture={gripper_open_target_aperture:.4f}m"
                        )
                        emit_action_completed(
                            "align_pregrasp",
                            ("reached_pregrasp_pose",),
                            pos_err=final_pos_err,
                            ori_err_deg=final_ori_err_deg,
                        )
                    elif phase_name == GraspPhase.DESCENT_TO_GRASP.value:
                        raw_pos_err, raw_ori_err_deg = descent_raw_observed_error()
                        geometry = descent_grasp_geometry_ready()
                        phase_name = GraspPhase.GRIPPER_CLOSE.value
                        stage_step = 0
                        hold_q = solver.get_current_q()
                        descent_anchor_grasp_target_transform = None
                        gripper_close_target_aperture = gripper.get_aperture()
                        mode_label = "gripper_close:holding"
                        grasp_accept_reason = (
                            "grasp_geometry_ready"
                            if bool(geometry.get("ready", False))
                            else "grasp_pose_reached"
                        )
                        print(
                            f"[state] phase={_phase_text(GraspPhase.GRIPPER_CLOSE.value)} "
                            f"reason={grasp_accept_reason} pos_err={final_pos_err:.5f}m "
                            f"ori_err={final_ori_err_deg:.2f}deg "
                            f"raw_obs_pos_err={raw_pos_err:.5f}m "
                            f"raw_obs_ori_err={raw_ori_err_deg:.2f}deg "
                            f"geom_lateral={geometry.get('lateral_err_m', float('inf')):.5f}m/"
                            f"{geometry.get('lateral_tol_m', float('inf')):.5f}m "
                            f"geom_plane={geometry.get('plane_err_m', float('inf')):.5f}m/"
                            f"{geometry.get('plane_tol_m', float('inf')):.5f}m"
                        )
                        emit_action_completed(
                            "descend_to_grasp",
                            (grasp_accept_reason,),
                            pos_err=final_pos_err,
                            ori_err_deg=final_ori_err_deg,
                            strict_pose_ready=within_stage_tolerance(
                                config,
                                GraspPhase.DESCENT_TO_GRASP.value,
                                final_pos_err,
                                final_ori_err_deg,
                            ),
                            grasp_ready_pos_tolerance=float(config.descent_grasp_ready_pos_tolerance),
                            grasp_ready_ori_tolerance_deg=float(config.descent_grasp_ready_ori_tolerance_deg),
                            raw_observed_pos_err=float(raw_pos_err),
                            raw_observed_ori_err_deg=float(raw_ori_err_deg),
                            grasp_geometry_ready=bool(geometry.get("ready", False)),
                            grasp_geometry_lateral_err_m=float(geometry.get("lateral_err_m", float("inf"))),
                            grasp_geometry_lateral_tol_m=float(geometry.get("lateral_tol_m", float("inf"))),
                            grasp_geometry_plane_err_m=float(geometry.get("plane_err_m", float("inf"))),
                            grasp_geometry_plane_tol_m=float(geometry.get("plane_tol_m", float("inf"))),
                            grasp_geometry_ori_err_deg=float(geometry.get("ori_err_deg", float("inf"))),
                            grasp_geometry_ori_tol_deg=float(geometry.get("ori_tol_deg", float("inf"))),
                        )
                    elif phase_name == GraspPhase.LIFT_AFTER_GRASP.value:
                        if config.place_after_lift:
                            if attached_body is None:
                                failure_reason = "place_requires_attachment"
                                break
                            if bool(config.base_shift_after_grasp_enabled):
                                shift_started, shift_delta = start_base_shift_to_anchor(
                                    GraspPhase.BASE_SHIFT_TO_PLACE.value,
                                    task_place_anchor(current_task),
                                    config.base_shift_after_grasp_xyz,
                                    reason="to_place_anchor",
                                )
                                if not shift_started:
                                    if not enter_preplace_align_after_lift(
                                        "lift_completed_place_anchor_already_reached",
                                        ("lift_completed", "base_shift_to_place_skipped"),
                                    ):
                                        break
                                    continue
                                active_target_transform = solver.get_current_tcp_transform()
                                active_target_pos, active_target_rot6d = transform_to_pos_rot6d(active_target_transform)
                                mode_label = "base_shift_to_place:initializing"
                                print(
                                    f"[state] phase={_phase_text(GraspPhase.BASE_SHIFT_TO_PLACE.value)} "
                                    f"reason=lift_completed target_anchor={tuple(float(v) for v in current_base_anchor_xyz)} "
                                    f"delta={tuple(float(v) for v in shift_delta)} "
                                    f"duration={float(config.base_shift_duration_s):.2f}s"
                                )
                                emit_action_completed(
                                    "lift_after_grasp",
                                    ("lift_completed", "base_shift_to_place_started"),
                                    pos_err=final_pos_err,
                                    ori_err_deg=final_ori_err_deg,
                                    base_shift_delta=tuple(float(v) for v in shift_delta),
                                    base_shift_target_anchor=tuple(float(v) for v in current_base_anchor_xyz),
                                )
                                continue
                            if place_object_body_name is None:
                                failure_reason = "missing_place_object_body"
                                break
                            if place_reference_body_transform is None:
                                failure_reason = "missing_place_reference_body"
                                break
                            current_place_body_position = active_place_body_position()
                            if current_task is not None and current_task.place_tcp_control_pose is not None:
                                place_target_mode = "predefined_place_pose"
                                (
                                    preplace_target_transform,
                                    place_target_transform,
                                    preplace_body_transform,
                                    place_body_transform,
                                    selected_place_xy,
                                    selected_place_debug,
                                ) = build_predefined_place_targets(current_task)
                            elif current_place_body_position is not None:
                                place_target_mode = "fixed_place_body_position"
                                (
                                    preplace_target_transform,
                                    place_target_transform,
                                    preplace_body_transform,
                                    place_body_transform,
                                    selected_place_xy,
                                    selected_place_debug,
                                ) = build_fixed_body_place_targets(
                                    attachment=attached_body,
                                    reference_body_transform=place_reference_body_transform,
                                    place_body_position=current_place_body_position,
                                )
                            else:
                                place_target_mode = str(config.place_target_mode).lower()
                            if place_target_mode in {"fixed_place_body_position", "predefined_place_pose"}:
                                pass
                            elif place_target_mode == "grasp_tcp_local_offset":
                                (
                                    preplace_target_transform,
                                    place_target_transform,
                                    preplace_body_transform,
                                    place_body_transform,
                                    selected_place_xy,
                                    selected_place_debug,
                                ) = build_grasp_offset_place_targets(
                                    attachment=attached_body,
                                    grasp_tcp_transform=solver.get_current_tcp_transform(),
                                    local_offset_xyz=config.place_tcp_local_offset_from_grasp,
                                )
                            elif place_target_mode == "place_xy_candidates":
                                place_orientation_mode = str(config.place_orientation_mode).lower()
                                if place_orientation_mode == "held":
                                    place_orientation_reference_transform = (
                                        np.asarray(solver.get_current_tcp_transform(), dtype=np.float64)
                                        @ np.asarray(attached_body["tcp_to_body"], dtype=np.float64)
                                    ).astype(np.float32)
                                elif place_orientation_mode == "initial":
                                    place_orientation_reference_transform = place_reference_body_transform
                                else:
                                    failure_reason = f"unsupported_place_orientation_mode:{config.place_orientation_mode}"
                                    break
                                try:
                                    (
                                        preplace_target_transform,
                                        place_target_transform,
                                        preplace_body_transform,
                                        place_body_transform,
                                        selected_place_xy,
                                        selected_place_debug,
                                    ) = select_reachable_place_targets(
                                        attachment=attached_body,
                                        reference_body_transform=place_reference_body_transform,
                                        orientation_reference_transform=place_orientation_reference_transform,
                                        primary_xy=config.place_xy,
                                    )
                                except RuntimeError as exc:
                                    failure_reason = str(exc)
                                    break
                            else:
                                failure_reason = f"unsupported_place_target_mode:{config.place_target_mode}"
                                break
                            phase_name = GraspPhase.PREPLACE_ALIGN.value
                            stage_step = 0
                            preplace_start_transform = solver.get_current_tcp_transform()
                            preplace_tcp_path = None
                            place_progress = 0.0
                            solver.use_approach_collision_environment()
                            set_solver_target_transform(preplace_target_transform, force=True)
                            solver.set_cost_evaluator(pose_alignment_cost)
                            clear_solver_target_joint(reset_nominal=True)
                            active_target_pos, active_target_rot6d = transform_to_pos_rot6d(preplace_target_transform)
                            active_target_transform = preplace_target_transform
                            mode_label = "preplace_align:initializing"
                            print(
                                f"[state] phase={_phase_text(GraspPhase.PREPLACE_ALIGN.value)} "
                                f"reason=lift_completed pos_err={final_pos_err:.5f}m "
                                f"ori_err={final_ori_err_deg:.2f}deg "
                                f"place_mode={selected_place_debug.get('mode', place_target_mode)} "
                                f"tcp_local_offset={selected_place_debug.get('tcp_local_offset', '-')} "
                                f"place_tcp_pos={selected_place_debug.get('place_tcp_pos', tuple(float(v) for v in place_target_transform[:3, 3]))} "
                                f"object_place_xy={tuple(float(v) for v in selected_place_xy)}"
                            )
                            emit_action_completed(
                                "lift_after_grasp",
                                ("lift_completed",),
                                pos_err=final_pos_err,
                                ori_err_deg=final_ori_err_deg,
                                place_xy=tuple(float(v) for v in selected_place_xy),
                                place_target_mode=selected_place_debug.get("mode", place_target_mode),
                                place_tcp_local_offset=selected_place_debug.get("tcp_local_offset"),
                                place_tcp_pos=selected_place_debug.get("place_tcp_pos"),
                            )
                        else:
                            converged = True
                            print(
                                f"[state] phase=done reason=lift_completed "
                                f"pos_err={final_pos_err:.5f}m ori_err={final_ori_err_deg:.2f}deg "
                                f"lift_height={float(config.lift_height_m):.4f}m"
                            )
                            emit_action_completed(
                                "lift_after_grasp",
                                ("lift_completed",),
                                pos_err=final_pos_err,
                                ori_err_deg=final_ori_err_deg,
                            )
                            break
                    elif phase_name == GraspPhase.BASE_SHIFT_TO_PLACE.value:
                        if not enter_preplace_align_after_lift(
                            "base_shift_to_place_completed",
                            ("lift_completed", "base_shift_to_place_completed"),
                        ):
                            break
                    elif phase_name == GraspPhase.PREPLACE_ALIGN.value:
                        phase_name = GraspPhase.DESCENT_TO_PLACE.value
                        stage_step = 0
                        place_progress = 0.0
                        place_start_transform = solver.get_current_tcp_transform()
                        place_tcp_path = None
                        if place_target_transform is None:
                            failure_reason = "missing_place_target"
                            break
                        solver.use_approach_collision_environment()
                        set_solver_target_transform(place_target_transform, force=True)
                        solver.set_cost_evaluator(pose_alignment_cost)
                        clear_solver_target_joint(reset_nominal=True)
                        active_target_pos, active_target_rot6d = transform_to_pos_rot6d(place_target_transform)
                        active_target_transform = place_target_transform
                        mode_label = "descent_to_place:initializing"
                        print(
                            f"[state] phase={_phase_text(GraspPhase.DESCENT_TO_PLACE.value)} "
                            f"reason=preplace_reached pos_err={final_pos_err:.5f}m "
                            f"ori_err={final_ori_err_deg:.2f}deg "
                            f"cartesian_step={float(config.place_cartesian_step_m):.4f}m"
                        )
                        emit_action_completed(
                            "align_preplace",
                            ("reached_preplace_pose",),
                            pos_err=final_pos_err,
                            ori_err_deg=final_ori_err_deg,
                        )
                    elif phase_name == GraspPhase.DESCENT_TO_PLACE.value:
                        phase_name = GraspPhase.GRIPPER_RELEASE.value
                        stage_step = 0
                        hold_q = solver.get_current_q()
                        gripper_close_target_aperture = gripper.get_aperture()
                        attached_body = None
                        released_body_after_place = True
                        mode_label = "gripper_release:holding"
                        print(
                            f"[state] phase={_phase_text(GraspPhase.GRIPPER_RELEASE.value)} "
                            f"reason=place_ready pos_err={final_pos_err:.5f}m "
                            f"ori_err={final_ori_err_deg:.2f}deg "
                            f"object_xy_err={_format_optional_float(place_release_status.get('object_xy_err'), 'm')} "
                            f"tcp_z_err={_format_optional_float(place_release_status.get('tcp_z_err'), 'm')} "
                            f"collision_penalty={_format_optional_float(place_release_status.get('collision_penalty'))}"
                        )
                        emit_action_completed(
                            "descend_to_place",
                            ("reached_place_pose",),
                            pos_err=final_pos_err,
                            ori_err_deg=final_ori_err_deg,
                            object_xy_err=float(place_release_status.get("object_xy_err", float("inf"))),
                            tcp_z_err=float(place_release_status.get("tcp_z_err", float("inf"))),
                            collision_penalty=float(place_release_status.get("collision_penalty", float("inf"))),
                            collision_safe=bool(place_release_status.get("collision_safe", False)),
                            release_ready_reason="object_xy_tcp_height",
                        )
                    elif phase_name == GraspPhase.POST_RELEASE_LIFT.value:
                        if bool(config.base_shift_after_place_enabled):
                            next_task = (
                                task_sequence[current_task_index + 1]
                                if multi_task_enabled and current_task_index + 1 < len(task_sequence)
                                else None
                            )
                            shift_started, shift_delta = start_base_shift_to_anchor(
                                GraspPhase.BASE_SHIFT_TO_PICK.value,
                                task_pick_anchor(next_task),
                                config.base_shift_after_place_xyz,
                                reason="to_next_pick_anchor" if next_task is not None else "final_pick_anchor",
                            )
                            if not shift_started:
                                task_summary = {
                                    "task_index": int(current_task_index),
                                    "object_body_name": active_object_body_name(),
                                    "final_phase": GraspPhase.POST_RELEASE_LIFT.value,
                                    "final_pos_err": float(final_pos_err),
                                    "final_ori_err_deg": float(final_ori_err_deg),
                                    "place_body_position": active_place_body_position(),
                                    "base_shift_after_place_delta": tuple(float(v) for v in shift_delta),
                                    "base_shift_target_anchor": tuple(float(v) for v in current_base_anchor_xyz),
                                }
                                snapshot_path = _save_current_state_xml_snapshot("post_release_lift_completed")
                                if snapshot_path is not None:
                                    task_summary["state_snapshot_xml"] = snapshot_path
                                completed_task_summaries.append(task_summary)
                                if next_task is not None:
                                    emit_action_completed(
                                        "finish_object_pick_place",
                                        ("object_placed", "gripper_empty", "release_completed"),
                                        **task_summary,
                                    )
                                    activate_task(current_task_index + 1)
                                    debug = annotate_debug({"best_cost": np.nan, "selected_source": "task_switch"})
                                    continue
                                converged = True
                                print(
                                    f"[state] phase=done reason=post_release_lift_completed "
                                    f"pos_err={final_pos_err:.5f}m ori_err={final_ori_err_deg:.2f}deg "
                                    f"lift_height={float(config.post_release_lift_height_m):.4f}m"
                                )
                                emit_action_completed(
                                    "return_arm_home",
                                    ("arm_returned_home",),
                                    pos_err=final_pos_err,
                                    ori_err_deg=final_ori_err_deg,
                                    lift_height=float(config.post_release_lift_height_m),
                                )
                                break
                            active_target_transform = solver.get_current_tcp_transform()
                            active_target_pos, active_target_rot6d = transform_to_pos_rot6d(active_target_transform)
                            mode_label = "base_shift_to_pick:initializing"
                            print(
                                f"[state] phase={_phase_text(GraspPhase.BASE_SHIFT_TO_PICK.value)} "
                                f"reason=post_release_lift_completed "
                                f"target_anchor={tuple(float(v) for v in current_base_anchor_xyz)} "
                                f"delta={tuple(float(v) for v in shift_delta)} "
                                f"duration={float(config.base_shift_duration_s):.2f}s"
                            )
                            emit_action_completed(
                                "post_release_lift",
                                ("post_release_lift_completed", "base_shift_to_pick_started"),
                                pos_err=final_pos_err,
                                ori_err_deg=final_ori_err_deg,
                                base_shift_delta=tuple(float(v) for v in shift_delta),
                                base_shift_target_anchor=tuple(float(v) for v in current_base_anchor_xyz),
                            )
                            continue
                        task_summary = {
                            "task_index": int(current_task_index),
                            "object_body_name": active_object_body_name(),
                            "final_phase": phase_name,
                            "final_pos_err": float(final_pos_err),
                            "final_ori_err_deg": float(final_ori_err_deg),
                            "place_body_position": active_place_body_position(),
                        }
                        snapshot_path = _save_current_state_xml_snapshot("post_release_lift_completed")
                        if snapshot_path is not None:
                            task_summary["state_snapshot_xml"] = snapshot_path
                        completed_task_summaries.append(task_summary)
                        if multi_task_enabled and current_task_index + 1 < len(task_sequence):
                            emit_action_completed(
                                "finish_object_pick_place",
                                ("object_placed", "gripper_empty", "release_completed"),
                                **task_summary,
                            )
                            activate_task(current_task_index + 1)
                            debug = annotate_debug({"best_cost": np.nan, "selected_source": "task_switch"})
                            continue
                        converged = True
                        print(
                            f"[state] phase=done reason=post_release_lift_completed "
                            f"pos_err={final_pos_err:.5f}m ori_err={final_ori_err_deg:.2f}deg "
                            f"lift_height={float(config.post_release_lift_height_m):.4f}m"
                        )
                        emit_action_completed(
                            "return_arm_home",
                            ("arm_returned_home",),
                            pos_err=final_pos_err,
                            ori_err_deg=final_ori_err_deg,
                            lift_height=float(config.post_release_lift_height_m),
                        )
                        break
                    elif phase_name == GraspPhase.BASE_SHIFT_TO_PICK.value:
                        if base_shift_reason == "initial_pick_anchor":
                            enter_pregrasp_align_after_base_shift("initial_pick_anchor_reached")
                            debug = annotate_debug({"best_cost": np.nan, "selected_source": "initial_pick_anchor"})
                            continue
                        task_summary = {
                            "task_index": int(current_task_index),
                            "object_body_name": active_object_body_name(),
                            "final_phase": phase_name,
                            "final_pos_err": float(final_pos_err),
                            "final_ori_err_deg": float(final_ori_err_deg),
                            "place_body_position": active_place_body_position(),
                            "base_shift_after_place_delta": tuple(float(v) for v in base_shift_total_delta),
                            "base_shift_target_anchor": tuple(float(v) for v in current_base_anchor_xyz),
                        }
                        snapshot_path = _save_current_state_xml_snapshot("base_shift_to_pick_completed")
                        if snapshot_path is not None:
                            task_summary["state_snapshot_xml"] = snapshot_path
                        completed_task_summaries.append(task_summary)
                        if multi_task_enabled and current_task_index + 1 < len(task_sequence):
                            emit_action_completed(
                                "finish_object_pick_place",
                                ("object_placed", "gripper_empty", "release_completed"),
                                **task_summary,
                            )
                            activate_task(current_task_index + 1)
                            debug = annotate_debug({"best_cost": np.nan, "selected_source": "task_switch"})
                            continue
                        converged = True
                        print(
                            f"[state] phase=done reason=post_release_lift_completed "
                            f"pos_err={final_pos_err:.5f}m ori_err={final_ori_err_deg:.2f}deg "
                            f"lift_height={float(config.post_release_lift_height_m):.4f}m"
                        )
                        emit_action_completed(
                            "return_arm_home",
                            ("arm_returned_home",),
                            pos_err=final_pos_err,
                            ori_err_deg=final_ori_err_deg,
                            lift_height=float(config.post_release_lift_height_m),
                        )
                        break
                    else:
                        converged = True
                        print(
                            f"[state] phase=done reason=pose_reached "
                            f"pos_err={final_pos_err:.5f}m ori_err={final_ori_err_deg:.2f}deg"
                        )
                        emit_action_completed(
                            phase_name,
                            ("reached_pregrasp_pose",),
                            pos_err=final_pos_err,
                            ori_err_deg=final_ori_err_deg,
                        )
                        break
                elif phase_name == GraspPhase.PREGRASP_ALIGN.value:
                    if pregrasp_progress < 1.0 - 1e-6:
                        pregrasp_plateau_counter = 0
                        previous_pregrasp_pos_err = final_pos_err
                        continue
                    stable_delta = (
                        previous_pregrasp_pos_err is not None
                        and abs(previous_pregrasp_pos_err - final_pos_err)
                        <= float(config.pregrasp_plateau_stable_delta_m)
                    )
                    if pregrasp_plateau_ready(
                        config=config,
                        pos_delta=final_pos_delta,
                        pos_err=final_pos_err,
                        ori_err_deg=final_ori_err_deg,
                        stable_delta=stable_delta,
                        mode_label=mode_label,
                    ):
                        pregrasp_plateau_counter += 1
                    else:
                        pregrasp_plateau_counter = 0
                    previous_pregrasp_pos_err = final_pos_err
                    if pregrasp_plateau_counter >= config.hold_steps:
                        phase_name = GraspPhase.GRIPPER_OPEN.value
                        stage_step = 0
                        hold_q = solver.get_current_q()
                        gripper_open_target_aperture = active_gripper_open_target_aperture()
                        descent_anchor_grasp_target_transform = None
                        active_target_pos = pregrasp_target_pos
                        active_target_rot6d = pregrasp_target_rot6d
                        active_target_transform = pregrasp_target_transform
                        pregrasp_plateau_counter = 0
                        previous_pregrasp_pos_err = None
                        mode_label = "gripper_open:holding"
                        print(
                            f"[state] phase={_phase_text(GraspPhase.GRIPPER_OPEN.value)} "
                            f"reason=pregrasp_plateau_accept pos_err={final_pos_err:.4f}m "
                            f"ori_err={final_ori_err_deg:.2f}deg "
                            f"xy_err={np.linalg.norm(final_pos_delta[:2]):.4f}m "
                            f"z_err={abs(float(final_pos_delta[2])):.4f}m "
                            f"open_target_aperture={gripper_open_target_aperture:.4f}m"
                        )
                        emit_action_completed(
                            "align_pregrasp",
                            ("reached_pregrasp_pose",),
                            pos_err=final_pos_err,
                            ori_err_deg=final_ori_err_deg,
                            accept_reason="pregrasp_plateau_accept",
                        )
            elif phase_name == GraspPhase.GRIPPER_OPEN.value:
                aperture = gripper.get_aperture()
                _, aperture_max = gripper.get_aperture_limits()
                if gripper_open_target_aperture is None:
                    gripper_open_target_aperture = active_gripper_open_target_aperture()
                _, finger_dq = gripper.get_joint_state()
                gripper_open_ready = bool(
                    aperture >= gripper_open_target_aperture - float(config.gripper_open_aperture_tol)
                    and float(np.linalg.norm(finger_dq)) <= float(config.gripper_open_velocity_tol)
                )
                if gripper_open_ready:
                    refresh_dynamic_grasp_targets()
                    phase_name = GraspPhase.DESCENT_TO_GRASP.value
                    stage_step = 0
                    descent_start_transform = solver.get_current_tcp_transform()
                    descent_anchor_grasp_target_transform = (
                        raw_grasp_target_transform.copy()
                        if raw_grasp_target_transform is not None
                        else grasp_target_transform.copy()
                    )
                    descent_tcp_path = None
                    descent_command_transform, descent_progress = build_limited_cartesian_step_target(
                        start_transform=descent_start_transform,
                        final_transform=grasp_target_transform,
                        step_index=1,
                        cartesian_step_m=config.descent_cartesian_step_m,
                        limits=config.motion_limits,
                        command_dt=config.command_dt,
                    )
                    solver.use_no_collision_environment()
                    set_solver_target_transform(descent_command_transform, force=True)
                    solver.set_cost_evaluator(descent_alignment_cost)
                    clear_solver_target_joint(reset_nominal=True)

                    active_target_pos = grasp_target_pos
                    active_target_rot6d = grasp_target_rot6d
                    active_target_transform = grasp_target_transform
                    mode_label = "descent_to_grasp:initializing"
                    print(
                        f"[state] phase={_phase_text(GraspPhase.DESCENT_TO_GRASP.value)} "
                        f"aperture={aperture:.4f}/{gripper_open_target_aperture:.4f} "
                        f"physical_max={aperture_max:.4f} "
                        f"target_local_offset={tuple(float(v) for v in config.descent_target_local_offset)} "
                        f"cartesian_step={float(config.descent_cartesian_step_m):.4f}m"
                    )
                    emit_action_completed(
                        "open_gripper",
                        ("gripper_open",),
                        aperture=aperture,
                        aperture_target=gripper_open_target_aperture,
                        aperture_max=aperture_max,
                    )
            elif phase_name == GraspPhase.GRIPPER_CLOSE.value:
                aperture = gripper.get_aperture()
                aperture_min, _ = gripper.get_aperture_limits()
                _, finger_dq = gripper.get_joint_state()
                gripper_close_ready = bool(
                    aperture <= aperture_min + float(config.gripper_close_aperture_tol)
                    and float(np.linalg.norm(finger_dq)) <= float(config.gripper_close_velocity_tol)
                )
                gripper_contact_ready = bool(
                    config.lift_after_grasp
                    and gripper_close_target_aperture is not None
                    and float(gripper_close_target_aperture)
                    <= aperture_min + float(config.gripper_min_aperture_target_epsilon)
                    and stage_step >= int(config.gripper_contact_min_steps)
                    and float(np.linalg.norm(finger_dq)) <= float(config.gripper_close_velocity_tol)
                )
                if gripper_close_ready or gripper_contact_ready:
                    if config.lift_after_grasp:
                        phase_name = GraspPhase.LIFT_AFTER_GRASP.value
                        stage_step = 0
                        hold_counter = 0
                        lift_progress = 0.0
                        lift_start_transform = solver.get_current_tcp_transform()
                        lift_tcp_path = None
                        current_attach_body_name = active_object_body_name()
                        if current_attach_body_name is not None:
                            attached_body = make_body_attachment(
                                solver,
                                body_name=current_attach_body_name,
                                tcp_transform=lift_start_transform,
                            )
                        lift_target_transform = lift_start_transform.copy()
                        lift_target_transform[:3, 3] += np.asarray(
                            [0.0, 0.0, float(config.lift_height_m)], dtype=np.float32
                        )
                        solver.use_approach_collision_environment()
                        set_solver_target_transform(lift_start_transform, force=True)
                        solver.set_cost_evaluator(pose_alignment_cost)
                        clear_solver_target_joint(reset_nominal=True)

                        active_target_pos, active_target_rot6d = transform_to_pos_rot6d(lift_target_transform)
                        active_target_transform = lift_target_transform
                        mode_label = "lift_after_grasp:initializing"
                        print(
                            f"[state] phase={_phase_text(GraspPhase.LIFT_AFTER_GRASP.value)} "
                            f"reason={'contact_stable' if gripper_contact_ready else 'closed_tolerance'} "
                            f"aperture={aperture:.4f}/{aperture_min:.4f} "
                            f"lift_height={float(config.lift_height_m):.4f}m "
                            f"cartesian_step={float(config.lift_cartesian_step_m):.4f}m "
                            f"attached_body={current_attach_body_name}"
                        )
                        emit_action_completed(
                            "close_gripper",
                            ("gripper_closed_or_contact_stable", "object_held"),
                            aperture=aperture,
                            aperture_min=aperture_min,
                            reason="contact_stable" if gripper_contact_ready else "closed_tolerance",
                            attached_body=current_attach_body_name,
                        )
                    else:
                        converged = True
                        break
            elif phase_name == GraspPhase.GRIPPER_RELEASE.value:
                aperture = gripper.get_aperture()
                _, aperture_max = gripper.get_aperture_limits()
                _, finger_dq = gripper.get_joint_state()
                release_ready = bool(
                    aperture >= aperture_max - float(config.gripper_open_aperture_tol)
                    and float(np.linalg.norm(finger_dq)) <= float(config.gripper_open_velocity_tol)
                )
                if release_ready:
                    emit_action_completed(
                        "release_gripper",
                        ("object_placed", "gripper_empty", "release_completed"),
                        aperture=aperture,
                        aperture_max=aperture_max,
                        released_body=released_body_after_place,
                    )
                    phase_name = GraspPhase.POST_RELEASE_CLOSE.value
                    stage_step = 0
                    hold_q = solver.get_current_q()
                    gripper_close_target_aperture = gripper.get_aperture()
                    mode_label = "post_release_close:holding"
                    print(
                        f"[state] phase={_phase_text(GraspPhase.POST_RELEASE_CLOSE.value)} "
                        f"reason=release_completed aperture={aperture:.4f}/{aperture_max:.4f} "
                        f"released_body={released_body_after_place}"
                    )
            elif phase_name == GraspPhase.POST_RELEASE_CLOSE.value:
                aperture = gripper.get_aperture()
                aperture_min, _ = gripper.get_aperture_limits()
                _, finger_dq = gripper.get_joint_state()
                post_close_ready = bool(
                    aperture <= aperture_min + float(config.gripper_close_aperture_tol)
                    and float(np.linalg.norm(finger_dq)) <= float(config.gripper_close_velocity_tol)
                )
                post_close_target_ready = bool(
                    gripper_close_target_aperture is not None
                    and float(gripper_close_target_aperture)
                    <= aperture_min + float(config.gripper_min_aperture_target_epsilon)
                    and float(np.linalg.norm(finger_dq)) <= float(config.gripper_close_velocity_tol)
                )
                if post_close_ready or post_close_target_ready:
                    phase_name = GraspPhase.POST_RELEASE_LIFT.value
                    stage_step = 0
                    hold_counter = 0
                    post_release_lift_progress = 0.0
                    post_release_lift_start_transform = solver.get_current_tcp_transform()
                    post_release_lift_target_transform = post_release_lift_start_transform.copy()
                    post_release_lift_target_transform[:3, 3] += np.asarray(
                        [0.0, 0.0, float(config.post_release_lift_height_m)], dtype=np.float32
                    )
                    post_release_lift_tcp_path = None
                    solver.use_approach_collision_environment()
                    set_solver_target_transform(post_release_lift_start_transform, force=True)
                    solver.set_cost_evaluator(pose_alignment_cost)
                    clear_solver_target_joint(reset_nominal=True)
                    active_target_pos, active_target_rot6d = transform_to_pos_rot6d(post_release_lift_target_transform)
                    active_target_transform = post_release_lift_target_transform
                    mode_label = "post_release_lift:initializing"
                    print(
                        f"[state] phase={_phase_text(GraspPhase.POST_RELEASE_LIFT.value)} "
                        f"reason=post_release_close_completed aperture={aperture:.4f}/{aperture_min:.4f} "
                        f"tcp_lift_height={float(config.post_release_lift_height_m):.4f}m"
                    )
                    emit_action_completed(
                        "post_release_close",
                        ("gripper_closed_or_contact_stable",),
                        aperture=aperture,
                        aperture_min=aperture_min,
                    )
            elif phase_name == GraspPhase.RETURN_HOME.value:
                q_now, dq_now = inner_loop.get_joint_state()
                joint_err = float(np.linalg.norm(np.asarray(q_now, dtype=np.float64) - home_q))
                joint_speed = float(np.linalg.norm(dq_now))
                if (
                    joint_err <= float(config.return_home_joint_tolerance_rad)
                    and joint_speed <= float(config.return_home_velocity_tolerance_radps)
                ):
                    converged = True
                    print(
                        f"[state] phase=done reason=return_home_completed "
                        f"joint_err={joint_err:.5f}rad joint_speed={joint_speed:.5f}rad/s"
                    )
                    emit_action_completed(
                        "return_arm_home",
                        ("arm_returned_home",),
                        joint_err=joint_err,
                        joint_speed=joint_speed,
                    )
                    break

            step += 1

            sleep_time = config.command_dt - (time.time() - loop_start)
            if render_callback is not None and sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        _request_interrupt()
        print("[result] interrupted=True reason=KeyboardInterrupt, saving partial trajectory...", flush=True)
    finally:
        tcp_transform = solver.get_current_tcp_transform()
        tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
        final_pos_err = float(np.linalg.norm(tcp_pos - active_target_pos))
        final_ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d[None, :], active_target_rot6d)[0]))
        q_final = solver.get_current_q()

        if phase_name == GraspPhase.LIFT_AFTER_GRASP.value:
            final_target_body = GraspPhase.LIFT_AFTER_GRASP.value
        elif phase_name in {
            GraspPhase.PREPLACE_ALIGN.value,
            GraspPhase.DESCENT_TO_PLACE.value,
            GraspPhase.GRIPPER_RELEASE.value,
            GraspPhase.POST_RELEASE_CLOSE.value,
            GraspPhase.POST_RELEASE_LIFT.value,
        }:
            final_target_body = phase_name
        else:
            final_target_body = config.descent_target_body_name
        print(f"[result] converged={bool(converged)}")
        if failure_reason is not None:
            print(f"[result] failure_reason={_failure_text(failure_reason)}({failure_reason})")
        print(f"[result] final_phase={_phase_text(phase_name)}")
        print(f"[result] final_target_body={final_target_body}")
        print(f"[result] final_target_local_offset={config.descent_target_local_offset}")
        print("[result] final_target_transform:")
        print(active_target_transform)
        print(f"[result] final_pos_err={final_pos_err:.6f}m")
        print(f"[result] final_ori_err={final_ori_err_deg:.3f}deg")
        print(f"[result] final_left_arm_q={q_final}")
        _save_recording(final_pos_err, final_ori_err_deg)
        if previous_sigterm_handler is not None and hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, previous_sigterm_handler)
        if not config.headless:
            try:
                viewer_ctx.close()
            except Exception:
                pass
        solver.close()
        final_result = GraspExecutionResult(
            converged=bool(converged),
            final_phase=str(phase_name),
            trajectory_path=saved_trajectory_path,
            final_pos_err=float(final_pos_err),
            final_ori_err_deg=float(final_ori_err_deg),
        )
    if final_result is None:
        raise RuntimeError("Pipeline finished without producing a result.")
    return final_result


if __name__ == "__main__":
    run_pipeline()


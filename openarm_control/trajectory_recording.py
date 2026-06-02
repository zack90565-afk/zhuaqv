from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import sys
import time

if os.name == "nt":
    import msvcrt
else:
    import select
    import termios
    import tty

import mujoco
import numpy as np

from openarm_control.math.pose import orientation_error, transform_to_pos_rot6d
from openarm_control.robot.openarm_constants import LEFT_ROOT_BODY_NAME, ROBOT_BASE_BODY_NAME


@dataclass(frozen=True)
class TrajectoryMetadata:
    scene_path: str
    created_at: str
    playback_fps: float


class TrajectoryRecorder:
    def __init__(
        self,
        scene_path: Path,
        output_path: Path,
        playback_fps: float = 60.0,
        model=None,
        tcp_body_name: str = "openarm_left_hand_tcp",
    ):
        self.scene_path = str(Path(scene_path).resolve())
        self.output_path = Path(output_path).resolve()
        self.playback_fps = float(playback_fps)
        self.model = model
        self.tcp_body_name = str(tcp_body_name)
        self.tcp_body_id = -1
        self.left_root_body_id = -1
        self.robot_base_body_id = -1
        if self.model is not None:
            self.tcp_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.tcp_body_name)
            self.left_root_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, LEFT_ROOT_BODY_NAME)
            self.robot_base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_BASE_BODY_NAME)
        self._capture_period = 1.0 / max(self.playback_fps, 1e-6)
        self._next_capture_time: float | None = None
        self._qpos_frames: list[np.ndarray] = []
        self._qvel_frames: list[np.ndarray] = []
        self._left_root_body_pos_frames: list[np.ndarray] = []
        self._robot_base_body_pos_frames: list[np.ndarray] = []
        self._sim_times: list[float] = []
        self._phase_names: list[str] = []
        self._mode_labels: list[str] = []
        self._mppi_calls: list[int] = []
        self._pos_errs: list[float] = []
        self._ori_err_degs: list[float] = []
        self._selected_sources: list[str] = []
        self._best_costs: list[float] = []
        self._mean_costs: list[float] = []
        self._tracking_costs: list[float] = []
        self._action_smooth_costs: list[float] = []
        self._collision_safety_costs: list[float] = []
        self._singularity_costs: list[float] = []
        self._joint_limit_costs: list[float] = []
        self._total_costs: list[float] = []
        self._waypoint_indices: list[float] = []
        self._waypoint_counts: list[float] = []
        self._waypoint_pos_errs: list[float] = []
        self._waypoint_ori_err_degs: list[float] = []
        self._command_pos_errs: list[float] = []
        self._command_ori_err_degs: list[float] = []
        self._tcp_xs: list[float] = []
        self._tcp_ys: list[float] = []
        self._tcp_zs: list[float] = []
        self._command_target_xs: list[float] = []
        self._command_target_ys: list[float] = []
        self._command_target_zs: list[float] = []
        self._descent_raw_observed_pos_errs: list[float] = []
        self._descent_raw_observed_ori_err_degs: list[float] = []
        self._dynamic_target_raw_steps: list[float] = []
        self._dynamic_target_filter_lags: list[float] = []
        self._dynamic_target_position_alphas: list[float] = []
        self._dynamic_target_orientation_alphas: list[float] = []
        self._grasp_geometry_readies: list[float] = []
        self._grasp_geometry_lateral_errs: list[float] = []
        self._grasp_geometry_lateral_tols: list[float] = []
        self._grasp_geometry_plane_errs: list[float] = []
        self._grasp_geometry_plane_tols: list[float] = []
        self._grasp_geometry_ori_err_degs: list[float] = []
        self._mppi_delta_scales: list[float] = []
        self._mppi_noise_scales: list[float] = []
        self._raw_joint_delta_norms: list[float] = []
        self._raw_joint_delta_maxes: list[float] = []
        self._cmd_joint_delta_norms: list[float] = []
        self._cmd_joint_delta_maxes: list[float] = []
        self._command_filter_alphas: list[float] = []
        self._command_filter_max_delta_qs: list[float] = []
        self._command_filter_ratios: list[float] = []
        self._path_collision_safes: list[float] = []
        self._path_collision_maxes: list[float] = []
        self._path_min_hard_margins: list[float] = []
        self._path_min_soft_margins: list[float] = []
        self._path_hard_collision_flags: list[float] = []
        self._tcp_min_singular_values: list[float] = []
        self._tcp_condition_numbers: list[float] = []
        self._joint_limit_min_margin_ratios: list[float] = []
        self._joint_limit_nearest_joint_indices: list[float] = []
        self._task_indices: list[float] = []
        self._object_body_names: list[str] = []

    def capture(
        self,
        data,
        phase_name: str,
        mode_label: str,
        mppi_calls: int,
        pos_err: float,
        ori_err_deg: float,
        debug: dict | None = None,
        force: bool = False,
    ):
        sim_time = float(data.time)
        if not force:
            if self._next_capture_time is None:
                self._next_capture_time = sim_time
            if sim_time + 1e-9 < self._next_capture_time:
                return

        self._qpos_frames.append(np.asarray(data.qpos, dtype=np.float32).copy())
        self._qvel_frames.append(np.asarray(data.qvel, dtype=np.float32).copy())
        if self.model is not None and self.left_root_body_id >= 0:
            self._left_root_body_pos_frames.append(
                np.asarray(self.model.body_pos[self.left_root_body_id], dtype=np.float32).copy()
            )
        else:
            self._left_root_body_pos_frames.append(np.full((3,), np.nan, dtype=np.float32))
        if self.model is not None and self.robot_base_body_id >= 0:
            self._robot_base_body_pos_frames.append(
                np.asarray(self.model.body_pos[self.robot_base_body_id], dtype=np.float32).copy()
            )
        else:
            self._robot_base_body_pos_frames.append(np.full((3,), np.nan, dtype=np.float32))
        self._sim_times.append(sim_time)
        self._phase_names.append(str(phase_name))
        self._mode_labels.append(str(mode_label))
        self._mppi_calls.append(int(mppi_calls))
        self._pos_errs.append(float(pos_err))
        self._ori_err_degs.append(float(ori_err_deg))
        debug = {} if debug is None else debug
        self._selected_sources.append(str(debug.get("selected_source", "")))
        self._best_costs.append(_debug_float(debug, "best_cost"))
        self._mean_costs.append(_debug_float(debug, "mean_cost"))
        self._tracking_costs.append(_debug_float(debug, "tracking_cost"))
        self._action_smooth_costs.append(_debug_float(debug, "action_smooth_cost"))
        self._collision_safety_costs.append(_debug_float(debug, "collision_safety_cost"))
        self._singularity_costs.append(_debug_float(debug, "singularity_cost"))
        self._joint_limit_costs.append(_debug_float(debug, "joint_limit_cost"))
        self._total_costs.append(_debug_float(debug, "total_cost"))
        frame_metrics = self._compute_frame_metrics(data, debug)
        self._waypoint_indices.append(frame_metrics["waypoint_index"])
        self._waypoint_counts.append(frame_metrics["waypoint_count"])
        self._waypoint_pos_errs.append(frame_metrics["waypoint_pos_err"])
        self._waypoint_ori_err_degs.append(frame_metrics["waypoint_ori_err_deg"])
        self._command_pos_errs.append(frame_metrics["command_pos_err"])
        self._command_ori_err_degs.append(frame_metrics["command_ori_err_deg"])
        self._tcp_xs.append(frame_metrics["tcp_x"])
        self._tcp_ys.append(frame_metrics["tcp_y"])
        self._tcp_zs.append(frame_metrics["tcp_z"])
        self._command_target_xs.append(frame_metrics["command_target_x"])
        self._command_target_ys.append(frame_metrics["command_target_y"])
        self._command_target_zs.append(frame_metrics["command_target_z"])
        self._descent_raw_observed_pos_errs.append(_debug_float(debug, "descent_raw_observed_pos_err"))
        self._descent_raw_observed_ori_err_degs.append(_debug_float(debug, "descent_raw_observed_ori_err_deg"))
        self._dynamic_target_raw_steps.append(_debug_float(debug, "dynamic_target_raw_step_m"))
        self._dynamic_target_filter_lags.append(_debug_float(debug, "dynamic_target_filter_lag_m"))
        self._dynamic_target_position_alphas.append(_debug_float(debug, "dynamic_target_position_alpha"))
        self._dynamic_target_orientation_alphas.append(_debug_float(debug, "dynamic_target_orientation_alpha"))
        self._grasp_geometry_readies.append(_debug_float(debug, "grasp_geometry_ready"))
        self._grasp_geometry_lateral_errs.append(_debug_float(debug, "grasp_geometry_lateral_err_m"))
        self._grasp_geometry_lateral_tols.append(_debug_float(debug, "grasp_geometry_lateral_tol_m"))
        self._grasp_geometry_plane_errs.append(_debug_float(debug, "grasp_geometry_plane_err_m"))
        self._grasp_geometry_plane_tols.append(_debug_float(debug, "grasp_geometry_plane_tol_m"))
        self._grasp_geometry_ori_err_degs.append(_debug_float(debug, "grasp_geometry_ori_err_deg"))
        self._mppi_delta_scales.append(_debug_float(debug, "mppi_delta_scale"))
        self._mppi_noise_scales.append(_debug_float(debug, "mppi_noise_scale"))
        self._raw_joint_delta_norms.append(_debug_float(debug, "raw_joint_delta_norm"))
        self._raw_joint_delta_maxes.append(_debug_float(debug, "raw_joint_delta_max"))
        self._cmd_joint_delta_norms.append(_debug_float(debug, "cmd_joint_delta_norm"))
        self._cmd_joint_delta_maxes.append(_debug_float(debug, "cmd_joint_delta_max"))
        self._command_filter_alphas.append(_debug_float(debug, "command_filter_alpha"))
        self._command_filter_max_delta_qs.append(_debug_float(debug, "command_filter_max_delta_q"))
        self._command_filter_ratios.append(_debug_float(debug, "command_filter_ratio"))
        self._path_collision_safes.append(_debug_bool_float(debug, "path_collision_safe"))
        self._path_collision_maxes.append(_debug_float(debug, "path_collision_max"))
        self._path_min_hard_margins.append(_debug_float(debug, "path_min_hard_margin_m"))
        self._path_min_soft_margins.append(_debug_float(debug, "path_min_soft_margin_m"))
        self._path_hard_collision_flags.append(_debug_bool_float(debug, "path_has_hard_collision"))
        self._tcp_min_singular_values.append(_debug_float(debug, "tcp_min_singular_value"))
        self._tcp_condition_numbers.append(_debug_float(debug, "tcp_condition_number"))
        self._joint_limit_min_margin_ratios.append(_debug_float(debug, "joint_limit_min_margin_ratio"))
        self._joint_limit_nearest_joint_indices.append(_debug_float(debug, "joint_limit_nearest_joint_index"))
        self._task_indices.append(_debug_float(debug, "task_index"))
        self._object_body_names.append(str(debug.get("object_body_name", "")))
        if self._next_capture_time is None:
            self._next_capture_time = sim_time + self._capture_period
        else:
            while self._next_capture_time <= sim_time + 1e-9:
                self._next_capture_time += self._capture_period

    def _compute_frame_metrics(self, data, debug: dict) -> dict[str, float]:
        tcp_transform = self._current_tcp_transform(data)
        if tcp_transform is None:
            tcp_x = tcp_y = tcp_z = float("nan")
            tcp_pos = None
            tcp_rot6d = None
        else:
            tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
            tcp_x, tcp_y, tcp_z = (float(v) for v in tcp_pos)

        command_target_transform = debug.get("_command_target_transform")
        if command_target_transform is not None:
            command_target_transform = np.asarray(command_target_transform, dtype=np.float32).reshape(4, 4)
            command_target_pos, command_target_rot6d = transform_to_pos_rot6d(command_target_transform)
            command_target_x, command_target_y, command_target_z = (float(v) for v in command_target_pos)
            if tcp_pos is not None and tcp_rot6d is not None:
                command_pos_err = float(np.linalg.norm(tcp_pos - command_target_pos))
                command_ori_err_deg = float(
                    np.degrees(orientation_error(tcp_rot6d[None, :], command_target_rot6d)[0])
                )
            else:
                command_pos_err = _debug_float(debug, "command_pos_err")
                command_ori_err_deg = _debug_float(debug, "command_ori_err_deg")
        else:
            command_target_x = _debug_float(debug, "command_target_x")
            command_target_y = _debug_float(debug, "command_target_y")
            command_target_z = _debug_float(debug, "command_target_z")
            command_pos_err = _debug_float(debug, "command_pos_err")
            command_ori_err_deg = _debug_float(debug, "command_ori_err_deg")

        waypoint_index = _debug_float(debug, "index")
        waypoint_count = _debug_float(debug, "count")
        if np.isfinite(waypoint_index) and np.isfinite(waypoint_count) and command_target_transform is not None:
            waypoint_pos_err = command_pos_err
            waypoint_ori_err_deg = command_ori_err_deg
        else:
            waypoint_pos_err = _debug_float(debug, "waypoint_pos_err")
            waypoint_ori_err_deg = _debug_float(debug, "waypoint_ori_err_deg")

        return {
            "waypoint_index": waypoint_index,
            "waypoint_count": waypoint_count,
            "waypoint_pos_err": waypoint_pos_err,
            "waypoint_ori_err_deg": waypoint_ori_err_deg,
            "command_pos_err": command_pos_err,
            "command_ori_err_deg": command_ori_err_deg,
            "tcp_x": tcp_x,
            "tcp_y": tcp_y,
            "tcp_z": tcp_z,
            "command_target_x": command_target_x,
            "command_target_y": command_target_y,
            "command_target_z": command_target_z,
        }

    def _current_tcp_transform(self, data) -> np.ndarray | None:
        if self.model is None or self.tcp_body_id < 0:
            return None
        transform = np.eye(4, dtype=np.float32)
        transform[:3, 3] = np.asarray(data.xpos[self.tcp_body_id], dtype=np.float32)
        transform[:3, :3] = np.asarray(data.xmat[self.tcp_body_id], dtype=np.float32).reshape(3, 3)
        return transform

    def save(self) -> Path:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.output_path,
            scene_path=np.asarray(self.scene_path),
            created_at=np.asarray(datetime.now().isoformat(timespec="seconds")),
            playback_fps=np.asarray(self.playback_fps, dtype=np.float32),
            qpos=np.stack(self._qpos_frames, axis=0) if self._qpos_frames else np.zeros((0, 0), dtype=np.float32),
            qvel=np.stack(self._qvel_frames, axis=0) if self._qvel_frames else np.zeros((0, 0), dtype=np.float32),
            left_root_body_pos=(
                np.stack(self._left_root_body_pos_frames, axis=0)
                if self._left_root_body_pos_frames
                else np.zeros((0, 3), dtype=np.float32)
            ),
            robot_base_body_pos=(
                np.stack(self._robot_base_body_pos_frames, axis=0)
                if self._robot_base_body_pos_frames
                else np.zeros((0, 3), dtype=np.float32)
            ),
            sim_time=np.asarray(self._sim_times, dtype=np.float32),
            phase_name=np.asarray(self._phase_names, dtype="<U64"),
            mode_label=np.asarray(self._mode_labels, dtype="<U128"),
            mppi_calls=np.asarray(self._mppi_calls, dtype=np.int32),
            pos_err=np.asarray(self._pos_errs, dtype=np.float32),
            ori_err_deg=np.asarray(self._ori_err_degs, dtype=np.float32),
            selected_source=np.asarray(self._selected_sources, dtype="<U128"),
            best_cost=np.asarray(self._best_costs, dtype=np.float32),
            mean_cost=np.asarray(self._mean_costs, dtype=np.float32),
            tracking_cost=np.asarray(self._tracking_costs, dtype=np.float32),
            action_smooth_cost=np.asarray(self._action_smooth_costs, dtype=np.float32),
            collision_safety_cost=np.asarray(self._collision_safety_costs, dtype=np.float32),
            singularity_cost=np.asarray(self._singularity_costs, dtype=np.float32),
            joint_limit_cost=np.asarray(self._joint_limit_costs, dtype=np.float32),
            total_cost=np.asarray(self._total_costs, dtype=np.float32),
            waypoint_index=np.asarray(self._waypoint_indices, dtype=np.float32),
            waypoint_count=np.asarray(self._waypoint_counts, dtype=np.float32),
            waypoint_pos_err=np.asarray(self._waypoint_pos_errs, dtype=np.float32),
            waypoint_ori_err_deg=np.asarray(self._waypoint_ori_err_degs, dtype=np.float32),
            command_pos_err=np.asarray(self._command_pos_errs, dtype=np.float32),
            command_ori_err_deg=np.asarray(self._command_ori_err_degs, dtype=np.float32),
            tcp_x=np.asarray(self._tcp_xs, dtype=np.float32),
            tcp_y=np.asarray(self._tcp_ys, dtype=np.float32),
            tcp_z=np.asarray(self._tcp_zs, dtype=np.float32),
            command_target_x=np.asarray(self._command_target_xs, dtype=np.float32),
            command_target_y=np.asarray(self._command_target_ys, dtype=np.float32),
            command_target_z=np.asarray(self._command_target_zs, dtype=np.float32),
            descent_raw_observed_pos_err=np.asarray(self._descent_raw_observed_pos_errs, dtype=np.float32),
            descent_raw_observed_ori_err_deg=np.asarray(self._descent_raw_observed_ori_err_degs, dtype=np.float32),
            dynamic_target_raw_step_m=np.asarray(self._dynamic_target_raw_steps, dtype=np.float32),
            dynamic_target_filter_lag_m=np.asarray(self._dynamic_target_filter_lags, dtype=np.float32),
            dynamic_target_position_alpha=np.asarray(self._dynamic_target_position_alphas, dtype=np.float32),
            dynamic_target_orientation_alpha=np.asarray(self._dynamic_target_orientation_alphas, dtype=np.float32),
            grasp_geometry_ready=np.asarray(self._grasp_geometry_readies, dtype=np.float32),
            grasp_geometry_lateral_err_m=np.asarray(self._grasp_geometry_lateral_errs, dtype=np.float32),
            grasp_geometry_lateral_tol_m=np.asarray(self._grasp_geometry_lateral_tols, dtype=np.float32),
            grasp_geometry_plane_err_m=np.asarray(self._grasp_geometry_plane_errs, dtype=np.float32),
            grasp_geometry_plane_tol_m=np.asarray(self._grasp_geometry_plane_tols, dtype=np.float32),
            grasp_geometry_ori_err_deg=np.asarray(self._grasp_geometry_ori_err_degs, dtype=np.float32),
            mppi_delta_scale=np.asarray(self._mppi_delta_scales, dtype=np.float32),
            mppi_noise_scale=np.asarray(self._mppi_noise_scales, dtype=np.float32),
            raw_joint_delta_norm=np.asarray(self._raw_joint_delta_norms, dtype=np.float32),
            raw_joint_delta_max=np.asarray(self._raw_joint_delta_maxes, dtype=np.float32),
            cmd_joint_delta_norm=np.asarray(self._cmd_joint_delta_norms, dtype=np.float32),
            cmd_joint_delta_max=np.asarray(self._cmd_joint_delta_maxes, dtype=np.float32),
            command_filter_alpha=np.asarray(self._command_filter_alphas, dtype=np.float32),
            command_filter_max_delta_q=np.asarray(self._command_filter_max_delta_qs, dtype=np.float32),
            command_filter_ratio=np.asarray(self._command_filter_ratios, dtype=np.float32),
            path_collision_safe=np.asarray(self._path_collision_safes, dtype=np.float32),
            path_collision_max=np.asarray(self._path_collision_maxes, dtype=np.float32),
            path_min_hard_margin_m=np.asarray(self._path_min_hard_margins, dtype=np.float32),
            path_min_soft_margin_m=np.asarray(self._path_min_soft_margins, dtype=np.float32),
            path_has_hard_collision=np.asarray(self._path_hard_collision_flags, dtype=np.float32),
            tcp_min_singular_value=np.asarray(self._tcp_min_singular_values, dtype=np.float32),
            tcp_condition_number=np.asarray(self._tcp_condition_numbers, dtype=np.float32),
            joint_limit_min_margin_ratio=np.asarray(self._joint_limit_min_margin_ratios, dtype=np.float32),
            joint_limit_nearest_joint_index=np.asarray(self._joint_limit_nearest_joint_indices, dtype=np.float32),
            task_index=np.asarray(self._task_indices, dtype=np.float32),
            object_body_name=np.asarray(self._object_body_names, dtype="<U128"),
        )
        self._save_csv()
        return self.output_path

    def _save_csv(self) -> Path:
        csv_path = self.output_path.with_suffix(".csv")
        fieldnames = [
            "frame_idx",
            "sim_time",
            "phase_name",
            "mode_label",
            "selected_source",
            "mppi_calls",
            "pos_err",
            "ori_err_deg",
            "best_cost",
            "mean_cost",
            "tracking_cost",
            "action_smooth_cost",
            "collision_safety_cost",
            "singularity_cost",
            "joint_limit_cost",
            "total_cost",
            "waypoint_index",
            "waypoint_count",
            "waypoint_pos_err",
            "waypoint_ori_err_deg",
            "command_pos_err",
            "command_ori_err_deg",
            "tcp_x",
            "tcp_y",
            "tcp_z",
            "command_target_x",
            "command_target_y",
            "command_target_z",
            "descent_raw_observed_pos_err",
            "descent_raw_observed_ori_err_deg",
            "dynamic_target_raw_step_m",
            "dynamic_target_filter_lag_m",
            "dynamic_target_position_alpha",
            "dynamic_target_orientation_alpha",
            "grasp_geometry_ready",
            "grasp_geometry_lateral_err_m",
            "grasp_geometry_lateral_tol_m",
            "grasp_geometry_plane_err_m",
            "grasp_geometry_plane_tol_m",
            "grasp_geometry_ori_err_deg",
            "mppi_delta_scale",
            "mppi_noise_scale",
            "raw_joint_delta_norm",
            "raw_joint_delta_max",
            "cmd_joint_delta_norm",
            "cmd_joint_delta_max",
            "command_filter_alpha",
            "command_filter_max_delta_q",
            "command_filter_ratio",
            "path_collision_safe",
            "path_collision_max",
            "path_min_hard_margin_m",
            "path_min_soft_margin_m",
            "path_has_hard_collision",
            "tcp_min_singular_value",
            "tcp_condition_number",
            "joint_limit_min_margin_ratio",
            "joint_limit_nearest_joint_index",
            "task_index",
            "object_body_name",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for frame_idx in range(len(self._sim_times)):
                writer.writerow(
                    {
                        "frame_idx": frame_idx,
                        "sim_time": _format_float(self._sim_times[frame_idx]),
                        "phase_name": self._phase_names[frame_idx],
                        "mode_label": self._mode_labels[frame_idx],
                        "selected_source": self._selected_sources[frame_idx],
                        "mppi_calls": self._mppi_calls[frame_idx],
                        "pos_err": _format_float(self._pos_errs[frame_idx]),
                        "ori_err_deg": _format_float(self._ori_err_degs[frame_idx]),
                        "best_cost": _format_float(self._best_costs[frame_idx]),
                        "mean_cost": _format_float(self._mean_costs[frame_idx]),
                        "tracking_cost": _format_float(self._tracking_costs[frame_idx]),
                        "action_smooth_cost": _format_float(self._action_smooth_costs[frame_idx]),
                        "collision_safety_cost": _format_float(self._collision_safety_costs[frame_idx]),
                        "singularity_cost": _format_float(self._singularity_costs[frame_idx]),
                        "joint_limit_cost": _format_float(self._joint_limit_costs[frame_idx]),
                        "total_cost": _format_float(self._total_costs[frame_idx]),
                        "waypoint_index": _format_float(self._waypoint_indices[frame_idx]),
                        "waypoint_count": _format_float(self._waypoint_counts[frame_idx]),
                        "waypoint_pos_err": _format_float(self._waypoint_pos_errs[frame_idx]),
                        "waypoint_ori_err_deg": _format_float(self._waypoint_ori_err_degs[frame_idx]),
                        "command_pos_err": _format_float(self._command_pos_errs[frame_idx]),
                        "command_ori_err_deg": _format_float(self._command_ori_err_degs[frame_idx]),
                        "tcp_x": _format_float(self._tcp_xs[frame_idx]),
                        "tcp_y": _format_float(self._tcp_ys[frame_idx]),
                        "tcp_z": _format_float(self._tcp_zs[frame_idx]),
                        "command_target_x": _format_float(self._command_target_xs[frame_idx]),
                        "command_target_y": _format_float(self._command_target_ys[frame_idx]),
                        "command_target_z": _format_float(self._command_target_zs[frame_idx]),
                        "descent_raw_observed_pos_err": _format_float(self._descent_raw_observed_pos_errs[frame_idx]),
                        "descent_raw_observed_ori_err_deg": _format_float(self._descent_raw_observed_ori_err_degs[frame_idx]),
                        "dynamic_target_raw_step_m": _format_float(self._dynamic_target_raw_steps[frame_idx]),
                        "dynamic_target_filter_lag_m": _format_float(self._dynamic_target_filter_lags[frame_idx]),
                        "dynamic_target_position_alpha": _format_float(self._dynamic_target_position_alphas[frame_idx]),
                        "dynamic_target_orientation_alpha": _format_float(self._dynamic_target_orientation_alphas[frame_idx]),
                        "grasp_geometry_ready": _format_float(self._grasp_geometry_readies[frame_idx]),
                        "grasp_geometry_lateral_err_m": _format_float(self._grasp_geometry_lateral_errs[frame_idx]),
                        "grasp_geometry_lateral_tol_m": _format_float(self._grasp_geometry_lateral_tols[frame_idx]),
                        "grasp_geometry_plane_err_m": _format_float(self._grasp_geometry_plane_errs[frame_idx]),
                        "grasp_geometry_plane_tol_m": _format_float(self._grasp_geometry_plane_tols[frame_idx]),
                        "grasp_geometry_ori_err_deg": _format_float(self._grasp_geometry_ori_err_degs[frame_idx]),
                        "mppi_delta_scale": _format_float(self._mppi_delta_scales[frame_idx]),
                        "mppi_noise_scale": _format_float(self._mppi_noise_scales[frame_idx]),
                        "raw_joint_delta_norm": _format_float(self._raw_joint_delta_norms[frame_idx]),
                        "raw_joint_delta_max": _format_float(self._raw_joint_delta_maxes[frame_idx]),
                        "cmd_joint_delta_norm": _format_float(self._cmd_joint_delta_norms[frame_idx]),
                        "cmd_joint_delta_max": _format_float(self._cmd_joint_delta_maxes[frame_idx]),
                        "command_filter_alpha": _format_float(self._command_filter_alphas[frame_idx]),
                        "command_filter_max_delta_q": _format_float(self._command_filter_max_delta_qs[frame_idx]),
                        "command_filter_ratio": _format_float(self._command_filter_ratios[frame_idx]),
                        "path_collision_safe": _format_float(self._path_collision_safes[frame_idx]),
                        "path_collision_max": _format_float(self._path_collision_maxes[frame_idx]),
                        "path_min_hard_margin_m": _format_float(self._path_min_hard_margins[frame_idx]),
                        "path_min_soft_margin_m": _format_float(self._path_min_soft_margins[frame_idx]),
                        "path_has_hard_collision": _format_float(self._path_hard_collision_flags[frame_idx]),
                        "tcp_min_singular_value": _format_float(self._tcp_min_singular_values[frame_idx]),
                        "tcp_condition_number": _format_float(self._tcp_condition_numbers[frame_idx]),
                        "joint_limit_min_margin_ratio": _format_float(self._joint_limit_min_margin_ratios[frame_idx]),
                        "joint_limit_nearest_joint_index": _format_float(self._joint_limit_nearest_joint_indices[frame_idx]),
                        "task_index": _format_float(self._task_indices[frame_idx]),
                        "object_body_name": self._object_body_names[frame_idx],
                    }
                )
        return csv_path


def build_trajectory_output_path(scene_path: Path, trajectory_dir: Path, trajectory_path: Path | None = None) -> Path:
    if trajectory_path is not None:
        return Path(trajectory_path).resolve()
    scene_stem = Path(scene_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    # 每次运行创建独立目录，避免轨迹、CSV 和指标图混在同一个目录下。
    run_dir = Path(trajectory_dir).resolve() / f"{scene_stem}_{timestamp}"
    return run_dir / "trajectory.npz"


def find_latest_trajectory(trajectory_dir: Path) -> Path | None:
    trajectory_dir = Path(trajectory_dir).resolve()
    if not trajectory_dir.is_dir():
        return None
    # 递归查找以兼容新的分目录结构，同时保留对旧平铺 .npz 文件的支持。
    candidates = sorted(trajectory_dir.rglob("*.npz"), key=lambda item: item.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def replay_trajectory(
    trajectory_path: Path,
    scene_path: Path | None = None,
    playback_fps: float | None = None,
    speed_multiplier: float = 1.0,
    render_fps: float = 60.0,
    hide_body_names: tuple[str, ...] | list[str] = (),
    hide_target_poses: bool = False,
):
    trajectory_path = Path(trajectory_path).resolve()
    payload = np.load(trajectory_path)
    recorded_scene_path = Path(str(payload["scene_path"].item()))
    replay_scene_path = recorded_scene_path if scene_path is None else Path(scene_path).resolve()
    replay_fps = float(payload["playback_fps"].item()) if playback_fps is None else float(playback_fps)
    qpos_frames = np.asarray(payload["qpos"], dtype=np.float32)
    qvel_frames = np.asarray(payload["qvel"], dtype=np.float32)
    left_root_body_pos_frames = (
        np.asarray(payload["left_root_body_pos"], dtype=np.float32)
        if "left_root_body_pos" in payload.files
        else np.zeros((0, 3), dtype=np.float32)
    )
    robot_base_body_pos_frames = (
        np.asarray(payload["robot_base_body_pos"], dtype=np.float32)
        if "robot_base_body_pos" in payload.files
        else np.zeros((0, 3), dtype=np.float32)
    )
    sim_times = (
        np.asarray(payload["sim_time"], dtype=np.float32)
        if "sim_time" in payload.files
        else np.asarray([], dtype=np.float32)
    )
    phase_names = np.asarray(payload["phase_name"])
    mode_labels = np.asarray(payload["mode_label"])
    mppi_calls = np.asarray(payload["mppi_calls"], dtype=np.int32)
    pos_errs = np.asarray(payload["pos_err"], dtype=np.float32)
    ori_err_degs = np.asarray(payload["ori_err_deg"], dtype=np.float32)

    if qpos_frames.shape[0] == 0:
        raise ValueError(f"Trajectory file has no frames: {trajectory_path}")

    model = mujoco.MjModel.from_xml_path(str(replay_scene_path))
    data = mujoco.MjData(model)
    _hide_replay_bodies(
        model,
        hide_body_names=tuple(hide_body_names),
        hide_target_poses=bool(hide_target_poses),
    )
    left_root_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, LEFT_ROOT_BODY_NAME)
    robot_base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_BASE_BODY_NAME)
    from mujoco import viewer as mj_viewer

    speed_multiplier = max(float(speed_multiplier), 1e-6)
    render_fps = max(float(render_fps), 1e-6)
    frame_duration = 1.0 / max(replay_fps, 1e-6)
    frame_step = max(1, int(round(speed_multiplier * replay_fps / render_fps)))
    frame_indices = list(range(0, qpos_frames.shape[0], frame_step))
    if frame_indices[-1] != qpos_frames.shape[0] - 1:
        frame_indices.append(qpos_frames.shape[0] - 1)
    viewer_ctx = mj_viewer.launch_passive(model, data)
    use_sim_time_schedule = sim_times.shape[0] == qpos_frames.shape[0]
    last_frame_idx = -1
    try:
        data.qpos[:] = qpos_frames[0]
        data.qvel[:] = qvel_frames[0]
        if (
            robot_base_body_id >= 0
            and robot_base_body_pos_frames.shape[0] == qpos_frames.shape[0]
            and np.all(np.isfinite(robot_base_body_pos_frames[0]))
        ):
            model.body_pos[robot_base_body_id] = robot_base_body_pos_frames[0]
        elif (
            left_root_body_id >= 0
            and left_root_body_pos_frames.shape[0] == qpos_frames.shape[0]
            and np.all(np.isfinite(left_root_body_pos_frames[0]))
        ):
            model.body_pos[left_root_body_id] = left_root_body_pos_frames[0]
        if use_sim_time_schedule:
            data.time = float(sim_times[0])
        mujoco.mj_forward(model, data)
        viewer_ctx.set_texts(
            (
                mujoco.mjtFontScale.mjFONTSCALE_150,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                "Replay\nPhase\nMode\nMPPI calls\nPos err\nOri err",
                (
                    f"1/{qpos_frames.shape[0]} (ready)\n"
                    f"{phase_names[0]}\n"
                    f"{mode_labels[0]}\n"
                    f"{mppi_calls[0]}\n"
                    f"{pos_errs[0]:.4f} m\n"
                    f"{ori_err_degs[0]:.2f} deg"
                ),
            )
        )
        viewer_ctx.sync()
        if not _wait_for_space_to_start(viewer_ctx):
            return

        replay_wall_start = time.time()
        replay_sim_start = float(sim_times[0]) if use_sim_time_schedule else 0.0
        for frame_idx in frame_indices:
            if not viewer_ctx.is_running():
                break
            last_frame_idx = frame_idx
            frame_start = time.time()
            if use_sim_time_schedule:
                data.time = float(sim_times[frame_idx])
            data.qpos[:] = qpos_frames[frame_idx]
            data.qvel[:] = qvel_frames[frame_idx]
            if (
                robot_base_body_id >= 0
                and robot_base_body_pos_frames.shape[0] == qpos_frames.shape[0]
                and np.all(np.isfinite(robot_base_body_pos_frames[frame_idx]))
            ):
                model.body_pos[robot_base_body_id] = robot_base_body_pos_frames[frame_idx]
            elif (
                left_root_body_id >= 0
                and left_root_body_pos_frames.shape[0] == qpos_frames.shape[0]
                and np.all(np.isfinite(left_root_body_pos_frames[frame_idx]))
            ):
                model.body_pos[left_root_body_id] = left_root_body_pos_frames[frame_idx]
            mujoco.mj_forward(model, data)
            viewer_ctx.set_texts(
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "Replay\nPhase\nMode\nMPPI calls\nPos err\nOri err",
                    (
                        f"{frame_idx + 1}/{qpos_frames.shape[0]}\n"
                        f"{phase_names[frame_idx]}\n"
                        f"{mode_labels[frame_idx]}\n"
                        f"{mppi_calls[frame_idx]}\n"
                        f"{pos_errs[frame_idx]:.4f} m\n"
                        f"{ori_err_degs[frame_idx]:.2f} deg"
                    ),
                )
            )
            viewer_ctx.sync()
            if use_sim_time_schedule:
                sim_elapsed = float(sim_times[frame_idx]) - replay_sim_start
                target_wall_elapsed = sim_elapsed / speed_multiplier
                sleep_time = target_wall_elapsed - (time.time() - replay_wall_start)
            else:
                sleep_time = frame_duration - (time.time() - frame_start)
            if sleep_time > 0:
                time.sleep(sleep_time)
        if last_frame_idx >= 0:
            viewer_ctx.set_texts(
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "Replay\nPhase\nMode\nMPPI calls\nPos err\nOri err",
                    (
                        f"{last_frame_idx + 1}/{qpos_frames.shape[0]} (finished)\n"
                        f"{phase_names[last_frame_idx]}\n"
                        f"{mode_labels[last_frame_idx]}\n"
                        f"{mppi_calls[last_frame_idx]}\n"
                        f"{pos_errs[last_frame_idx]:.4f} m\n"
                        f"{ori_err_degs[last_frame_idx]:.2f} deg"
                    ),
                )
            )
        while viewer_ctx.is_running():
            viewer_ctx.sync()
            time.sleep(0.01)
    finally:
        pass


def _hide_replay_bodies(model, hide_body_names: tuple[str, ...], hide_target_poses: bool) -> None:
    body_names = {str(name).strip() for name in hide_body_names if str(name).strip()}
    if hide_target_poses:
        for body_id in range(model.nbody):
            body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            if (
                body_name in {"tcp_target_pose", "pregrasp_target_pose", "place_target_pose", "preplace_target_pose"}
                or body_name.endswith("_grasp_target_pose")
                or body_name.endswith("_pregrasp_target_pose")
                or body_name.endswith("_place_target_pose")
                or body_name.endswith("_preplace_target_pose")
            ):
                body_names.add(body_name)
    if not body_names:
        return

    hidden_body_ids: set[int] = set()
    for body_name in body_names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            print(f"[replay] warning: hide body not found: {body_name}")
            continue
        stack = [int(body_id)]
        while stack:
            current = stack.pop()
            if current in hidden_body_ids:
                continue
            hidden_body_ids.add(current)
            children = np.where(model.body_parentid == current)[0]
            stack.extend(int(child) for child in children if int(child) != current)

    hidden_geom_count = 0
    for geom_id in range(model.ngeom):
        if int(model.geom_bodyid[geom_id]) in hidden_body_ids:
            model.geom_rgba[geom_id, 3] = 0.0
            hidden_geom_count += 1
    print(f"[replay] hidden_bodies={len(hidden_body_ids)} hidden_geoms={hidden_geom_count}")


def _wait_for_space_to_start(viewer_ctx) -> bool:
    print("viewer_ready press 'Space' in terminal to start replay")
    if os.name == "nt":
        while viewer_ctx.is_running():
            viewer_ctx.sync()
            if msvcrt.kbhit():
                pressed = msvcrt.getwch()
                if pressed == " ":
                    print("start_key_received")
                    return True
            time.sleep(0.02)
        return False

    stdin = sys.stdin
    input_file = None
    close_input = False
    if hasattr(stdin, "fileno") and stdin.isatty():
        input_file = stdin
    else:
        try:
            input_file = open("/dev/tty", "r", encoding="utf-8", buffering=1)
            close_input = True
            print("stdin is not a tty, listening on /dev/tty for Space")
        except OSError:
            print("tty unavailable, starting replay immediately")
            return bool(viewer_ctx.is_running())

    fd = input_file.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while viewer_ctx.is_running():
            viewer_ctx.sync()
            ready, _, _ = select.select([fd], [], [], 0.02)
            if not ready:
                continue
            pressed = os.read(fd, 1).decode("utf-8", errors="ignore")
            if pressed == " ":
                print("start_key_received")
                return True
        return False
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        if close_input and input_file is not None:
            input_file.close()


def _debug_float(debug: dict, key: str) -> float:
    value = debug.get(key, np.nan)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _debug_bool_float(debug: dict, key: str) -> float:
    if key not in debug:
        return float("nan")
    value = debug.get(key)
    if isinstance(value, (bool, np.bool_)):
        return 1.0 if bool(value) else 0.0
    try:
        return 1.0 if bool(value) else 0.0
    except (TypeError, ValueError):
        return float("nan")


def _format_float(value: float) -> str:
    value = float(value)
    if np.isnan(value):
        return "nan"
    return f"{value:.9g}"

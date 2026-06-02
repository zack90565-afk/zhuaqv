from __future__ import annotations

"""抓取仿真命令行入口。

该脚本只负责串联三层流程：
1. 约束形成：解析场景、位姿、输出路径和运行参数；
2. 抓取预估：读取最终抓取位姿并生成预抓取位姿；
3. 抓取执行：生成目标场景并运行抓取状态机。
"""

import argparse
from dataclasses import replace
from pathlib import Path

from openarm_control.config import (
    DEFAULT_PREGRASP_MPPI_CONFIG,
    build_pregrasp_mppi_config,
)
from openarm_control.grasp.constraints import DEFAULT_PREGRASP_OFFSET_M, DEFAULT_SCENE_DIR, build_grasp_run_spec
from openarm_control.grasp.estimation import estimate_grasp_target
from openarm_control.task_graph import (
    ActionContext,
    Condition,
    GraphActionExecutor,
    build_default_pick_and_place_actions,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数，支持在不同场景包之间切换。"""
    parser = argparse.ArgumentParser(description="Run OpenArm grasp simulation from a scene bundle.")
    parser.add_argument(
        "--scene-dir",
        type=Path,
        default=DEFAULT_SCENE_DIR,
        help="Scene bundle directory. Defaults to scenes/bundles/mug_physical_grasp.",
    )
    parser.add_argument(
        "--base-scene",
        type=Path,
        default=None,
        help="Base MuJoCo XML. If omitted, infer from --scene-dir.",
    )
    parser.add_argument(
        "--tcp-pose",
        type=Path,
        default=None,
        help="4x4 TCP grasp pose .npy. If omitted, use <scene-dir>/best_tcp_pose.npy.",
    )
    parser.add_argument(
        "--tcp-pose-index",
        type=int,
        default=0,
        help="Index to use when --tcp-pose points to an array shaped (N, 4, 4).",
    )
    parser.add_argument(
        "--output-scene",
        type=Path,
        default=None,
        help="Generated XML path. Defaults to scenes/generated/<base_scene_stem>_tcp_targets.xml.",
    )
    parser.add_argument(
        "--pregrasp-offset",
        type=float,
        default=DEFAULT_PREGRASP_OFFSET_M,
        help="Pregrasp retreat distance in meters along visual blue axis -Z.",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Open live MuJoCo viewer instead of running headless.",
    )
    parser.add_argument(
        "--place-body-position",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=None,
        help="Desired final object body position in world coordinates.",
    )
    parser.add_argument(
        "--predictor-mode",
        choices=("mujoco", "pinn"),
        default="pinn",
        help="Prediction model used by MPPI/collision/IK. Defaults to pinn.",
    )
    return parser.parse_args(argv)


def build_execution_config(run_spec, generated_scene):
    """把场景运行约束转换为抓取配置。

    行为参数全部集中在 openarm_control/config.py 的 DEFAULT_PREGRASP_MPPI_CONFIG。
    这里只补入命令行决定的场景路径、body 名称、预测器模式和记录开关，避免运行入口再次覆盖阈值。
    """
    use_mujoco_predictor = run_spec.predictor_mode == "mujoco"
    base = DEFAULT_PREGRASP_MPPI_CONFIG
    horizon = base.mujoco_horizon if use_mujoco_predictor else base.horizon
    samples = base.mujoco_samples if use_mujoco_predictor else base.samples
    iterations = base.mujoco_iterations if use_mujoco_predictor else base.iterations
    descent_samples = base.mujoco_descent_samples if use_mujoco_predictor else base.descent_samples
    descent_iterations = base.mujoco_descent_iterations if use_mujoco_predictor else base.descent_iterations
    delta_q_limit = (
        base.delta_q_limit
        if base.delta_q_limit is not None
        else (run_spec.motion_limits.max_joint_step_rad,) * 7
    )
    return build_pregrasp_mppi_config(
        scene_path=generated_scene,
        checkpoint_dir=run_spec.checkpoint_dir,
        predictor_mode=run_spec.predictor_mode,
        target_body_name=run_spec.pregrasp_control_body_name,
        descent_target_body_name=run_spec.tcp_control_body_name,
        horizon=horizon,
        delta_q_limit=delta_q_limit,
        samples=samples,
        iterations=iterations,
        descent_samples=descent_samples,
        descent_iterations=descent_iterations,
        motion_limits=run_spec.motion_limits,
        record_trajectory=run_spec.record_trajectory,
        trajectory_dir=run_spec.trajectory_dir,
        trajectory_path=run_spec.trajectory_path,
        attach_body_after_grasp_name=run_spec.attach_body_after_grasp_name,
        place_object_body_name=run_spec.attach_body_after_grasp_name,
        playback_fps=run_spec.playback_fps,
        headless=run_spec.headless,
        print_every=run_spec.print_every,
        dynamic_grasp_reference_body_name=run_spec.grasp_reference_body_name,
        dynamic_tcp_pose_in_object=run_spec.tcp_pose_in_object,
        dynamic_pregrasp_pose_in_object=run_spec.pregrasp_pose_in_object,
        place_xy=(
            base.place_xy
            if run_spec.place_body_position is None
            else (float(run_spec.place_body_position[0]), float(run_spec.place_body_position[1]))
        ),
        place_body_position=(
            None
            if run_spec.place_body_position is None
            else (
                float(run_spec.place_body_position[0]),
                float(run_spec.place_body_position[1]),
                float(run_spec.place_body_position[2]),
            )
        ),
    )


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    run_spec = build_grasp_run_spec(args)
    target_spec = estimate_grasp_target(run_spec)
    run_spec = replace(
        run_spec,
        tcp_pose_in_object=target_spec.tcp_pose_in_object,
        pregrasp_pose_in_object=target_spec.pregrasp_pose_in_object,
    )
    context = ActionContext(
        args=args,
        execution_config_builder=build_execution_config,
        metadata={
            "assume_grasp_path_clear": True,
            "assume_place_region_available": True,
            "prefetched_run_spec": run_spec,
            "prefetched_target_spec": target_spec,
        },
    )
    executor = GraphActionExecutor(
        actions=build_default_pick_and_place_actions(),
        initial_conditions={
            Condition.SYSTEM_ONLINE,
            Condition.TASK_DISPATCHED,
        },
    )
    results = executor.run_sequence(
        [
            "start_pick_and_place",
            "generate_grasp_pose",
            "approach_grasp_object",
            "grasp_target_object",
            "move_to_place_region",
            "place_target_object",
            "return_arm_home",
        ],
        context,
    )
    for result in results:
        print(
            "graph_action_result="
            f"{result.action_name} success={result.success} "
            f"emitted={sorted(condition.value for condition in result.emitted_conditions)} "
            f"failed_reason={result.failed_reason}"
        )
    return context.execution_result if context.execution_result is not None else results[-1]


if __name__ == "__main__":
    main()

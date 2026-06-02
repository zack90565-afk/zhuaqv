"""左臂抓取任务外环主流程。

输入:
- 运行配置对象，包含场景路径、PINN 检查点、RRT 参数、MPPI 参数和视频参数。
- MuJoCo 场景、末端位姿预测器、全局规划器和内环控制器。

输出:
- 从机械臂初始状态直接规划到方块上方抓取点。
- 使用 RRT 负责全局关节路径，使用 MPPI 负责局部路径跟踪，
  并在 pose-align 阶段继续使用带 IK 锚点的 MPPI 做末端收敛。
- 生成 CSV 日志、跟踪图和可选的视频文件。
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from pathlib import Path

import mujoco
import numpy as np

from .analysis.plot_tracking_csv import generate_tracking_plots
from .config import DEFAULT_HOVER_RUN_CONFIG
from .config import HoverRunnerConfig
from .controllers.inner_loop_controller import LeftArmInnerLoopController
from .controllers.joint_command_profile import compute_target_dq_schedule
from .controllers.joint_trajectory_interpolator import JointCommandInterpolator
from .controllers.grasp_fsm import LeftGripperHardware
from .controllers.mppi_pose_controller import LEFT_TCP_BODY_NAME
from .controllers.mppi_pose_controller import build_joint_tracking_cost_evaluator
from .controllers.mppi_pose_controller import build_pose_alignment_cost_evaluator
from .controllers.mppi_pose_controller import build_vertical_descent_cost_evaluator
from .controllers.mppi_pose_controller import build_vertical_lift_cost_evaluator
from .controllers.mppi_pose_controller import MPPIPoseSolver
from .controllers.mppi_pose_controller import orientation_error
from .controllers.mppi_pose_controller import transform_to_pos_rot6d
from .logging_utils import build_inner_step_logger
from .path_utils import build_joint_path_arc_lengths
from .path_utils import project_joint_to_path_distance
from .path_utils import sample_joint_path_at_distance
from .planning.global_joint_planner import JointSpaceCollisionChecker
from .planning.global_joint_planner import RRTConnectConfig
from .planning.global_joint_planner import RRTConnectPlanner
from .planning.global_joint_planner import solve_pose_goal_joint
from .pose_alignment import solve_high_precision_pose_ik
from .runtime.csv_run_logger import GraspRunCSVLogger
from .runtime.csv_run_logger import rotation_matrix_to_quaternion
from .runtime.simulation_video import SimulationVideoRecorder
from .scene_utils import build_hanging_target_transform
from .scene_utils import build_vertical_descent_transforms
from .scene_utils import build_vertical_lift_transforms
from .scene_utils import build_viewer_marker_callback
from .scene_utils import compose_render_callbacks
from .scene_utils import get_body_transform
from .scene_utils import get_cube_obstacle
from .scene_utils import get_relevant_contacts
from .scene_utils import get_stable_cube_pose
from .scene_utils import get_stable_grasp_target_pos
from .scene_utils import predict_tcp_transform_from_q


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE = ROOT / "assets" / "mujoco" / "scene.xml"


@dataclass
class HoverTaskRuntime:
    """抓取任务运行时对象集合。

    输入:
    - 场景路径、目标位姿以及控制器初始化所需参数。

    输出:
    - 主流程执行时反复使用的目标位姿、求解器、内环控制器与日志器。
    """

    scene_path: Path
    cube_pos: np.ndarray
    hover_target_transform: np.ndarray
    hover_target_pos: np.ndarray
    hover_target_rot6d: np.ndarray
    descent_target_transform: np.ndarray
    descent_target_pos: np.ndarray
    descent_target_rot6d: np.ndarray
    monitor_target_transform: np.ndarray
    solver: MPPIPoseSolver
    inner_loop: LeftArmInnerLoopController
    gripper: LeftGripperHardware
    command_interpolator: JointCommandInterpolator
    run_logger: GraspRunCSVLogger


@dataclass
class GlobalPlanningContext:
    """外环全局规划阶段生成的中间结果。"""

    collision_checker: JointSpaceCollisionChecker
    tracking_waypoints: np.ndarray
    tracking_arc_lengths: np.ndarray
    pose_alignment_cost: object
    joint_tracking_cost: object
    vertical_descent_cost: object
    vertical_lift_cost: object
    q_goal: np.ndarray
    ik_debug: dict
    target_ik_q: np.ndarray
    target_ik_debug: dict


@dataclass
class VisualRuntime:
    """渲染与录像相关运行时对象。"""

    viewer: object
    render_callback: object
    video_recorder: object


def _rotation_matrix_to_rot6d(rotation_matrix):
    """将 3x3 旋转矩阵转换为连续 6D 姿态表示。"""

    rotation_matrix = np.asarray(rotation_matrix, dtype=np.float32).reshape(3, 3)
    return np.concatenate([rotation_matrix[:, 0], rotation_matrix[:, 1]], axis=0)[None, :]


def _build_task_runtime(config):
    """初始化抓取任务的核心运行对象。

    输入:
    - `config`：抓取任务配置。

    输出:
    - `HoverTaskRuntime`，包含目标位姿、求解器、内环控制器和日志器。
    """

    scene_path = config.scene.resolve()
    cube_pos, _ = get_stable_cube_pose(scene_path, ROOT)
    grasp_target_pos = get_stable_grasp_target_pos(
        scene_path,
        ROOT,
        geom_name="grasp_cube_lower_geom",
    )
    # 当前任务重新定义为“从上方到达抓取点”，目标位姿直接由顶部抓取工具生成。
    hover_target_transform = build_hanging_target_transform(cube_pos, config.top_grasp_height)
    hover_target_pos, hover_target_rot6d = transform_to_pos_rot6d(hover_target_transform)
    descent_target_transform = hover_target_transform.copy()
    descent_target_transform[:3, 3] = np.asarray(grasp_target_pos, dtype=np.float32)
    descent_target_pos, descent_target_rot6d = transform_to_pos_rot6d(descent_target_transform)

    solver = MPPIPoseSolver(
        scene_path=scene_path,
        checkpoint_dir=config.checkpoint_dir,
        predictor_backend=config.predictor_backend,
        horizon=config.horizon,
        num_samples=config.samples,
        num_iterations=config.iterations,
        temperature=config.temperature,
        delta_q_limit=[config.delta_q_limit] * 7,
        noise_sigma=[config.noise_sigma] * 7,
    )
    inner_loop = LeftArmInnerLoopController(solver.model, solver.data)
    gripper = LeftGripperHardware(solver.model, solver.data)
    command_interpolator = JointCommandInterpolator(
        initial_q=solver.get_current_q(),
        initial_dq=np.zeros(7, dtype=np.float64),
    )
    run_logger = GraspRunCSVLogger(ROOT / "result")
    return HoverTaskRuntime(
        scene_path=scene_path,
        cube_pos=cube_pos.astype(np.float32),
        hover_target_transform=hover_target_transform,
        hover_target_pos=hover_target_pos,
        hover_target_rot6d=hover_target_rot6d,
        descent_target_transform=descent_target_transform,
        descent_target_pos=descent_target_pos,
        descent_target_rot6d=descent_target_rot6d,
        monitor_target_transform=hover_target_transform.copy(),
        solver=solver,
        inner_loop=inner_loop,
        gripper=gripper,
        command_interpolator=command_interpolator,
        run_logger=run_logger,
    )


def _build_global_planning_context(config, runtime: HoverTaskRuntime):
    """完成预抓取位姿的全局关节规划。

    输入:
    - `config`：抓取任务配置。
    - `runtime`：已初始化的任务运行对象。

    输出:
    - `GlobalPlanningContext`，包含全局路径、碰撞检查器和代价评估器。
    """

    solver = runtime.solver
    initial_cube_obstacle = get_cube_obstacle(
        solver.model,
        solver.data,
        clearance=config.cube_clearance,
        weight=config.cube_weight,
    )
    planner_obstacles = list(solver.table_obstacles) + [initial_cube_obstacle]
    solver.controller.table_obstacles = planner_obstacles

    collision_checker = JointSpaceCollisionChecker(
        predictor=solver.predictor,
        table_obstacles=planner_obstacles,
        static_robot_points=solver.static_robot_points,
        static_robot_radii=solver.static_robot_radii,
        left_root_pos=solver.left_root_pos,
        left_chain_radii=solver.left_chain_radii,
        tcp_attached_offsets_local=solver.tcp_attached_offsets_local,
        tcp_attached_radii=solver.tcp_attached_radii,
        q_mins=solver.q_mins,
        q_maxs=solver.q_maxs,
    )
    q_start = solver.get_current_q()
    q_goal, ik_debug = solve_pose_goal_joint(
        predictor=solver.predictor,
        target_transform=runtime.hover_target_transform,
        q_mins=solver.q_mins,
        q_maxs=solver.q_maxs,
        init_q=q_start,
        collision_checker=collision_checker,
        num_samples=config.goal_ik_samples,
        num_iterations=config.goal_ik_iterations,
    )
    target_ik_q, target_ik_debug = solve_high_precision_pose_ik(
        predictor=solver.predictor,
        target_transform=runtime.hover_target_transform,
        q_mins=solver.q_mins,
        q_maxs=solver.q_maxs,
        init_q=q_goal,
        collision_checker=collision_checker,
        candidate_qs=[q_start, q_goal],
    )
    planner = RRTConnectPlanner(
        collision_checker=collision_checker,
        q_mins=solver.q_mins,
        q_maxs=solver.q_maxs,
        config=RRTConnectConfig(
            max_iterations=config.rrt_max_iterations,
            step_size=config.rrt_step_size,
            goal_bias=config.rrt_goal_bias,
            edge_step=config.rrt_edge_step,
            shortcut_passes=config.rrt_shortcut_passes,
            waypoint_spacing=config.waypoint_spacing,
        ),
    )
    planned_path = planner.plan(q_start, q_goal)
    # 这里把抓取点对应的 goal q 也纳入路径跟踪终点，
    # 这样双模态切换点就被明确定义为“到达抓取点”。
    tracking_waypoints = planned_path[1:].copy() if planned_path.shape[0] > 1 else np.zeros((0, 7), dtype=np.float32)
    tracking_arc_lengths = (
        build_joint_path_arc_lengths(tracking_waypoints)
        if tracking_waypoints.shape[0] > 0
        else np.zeros((0,), dtype=np.float32)
    )
    return GlobalPlanningContext(
        collision_checker=collision_checker,
        tracking_waypoints=tracking_waypoints,
        tracking_arc_lengths=tracking_arc_lengths,
        pose_alignment_cost=build_pose_alignment_cost_evaluator(),
        joint_tracking_cost=build_joint_tracking_cost_evaluator(),
        vertical_descent_cost=build_vertical_descent_cost_evaluator(),
        vertical_lift_cost=build_vertical_lift_cost_evaluator(),
        q_goal=q_goal,
        ik_debug=ik_debug,
        target_ik_q=target_ik_q,
        target_ik_debug=target_ik_debug,
    )


def _print_global_planning_summary(config, planning_context: GlobalPlanningContext):
    """打印全局规划阶段的关键调试信息。"""

    print(f"global_goal_q={planning_context.q_goal}")
    print(
        f"goal_ik best_pos_err={planning_context.ik_debug['best_pos_err']:.6f} m "
        f"best_ori_err_deg={planning_context.ik_debug['best_ori_err_deg']:.3f} "
        f"collision_free={planning_context.ik_debug['collision_free']}"
    )
    print(f"target_ik_q={planning_context.target_ik_q}")
    print(
        f"target_ik best_pos_err={planning_context.target_ik_debug['best_pos_err']:.6f} m "
        f"best_ori_err_deg={planning_context.target_ik_debug['best_ori_err_deg']:.3f} "
        f"collision_free={planning_context.target_ik_debug['collision_free']} "
        f"pipeline={planning_context.target_ik_debug['pipeline']}"
    )
    print(
        f"rrt_path_nodes={planning_context.tracking_waypoints.shape[0] + 2} "
        f"tracking_waypoints={planning_context.tracking_waypoints.shape[0]} "
        f"step_size={config.rrt_step_size:.3f} "
        f"waypoint_spacing={config.waypoint_spacing:.3f}"
    )


def _print_target_summary(config, runtime: HoverTaskRuntime):
    """打印上方抓取目标位姿摘要。"""

    print(f"top_grasp_target height={float(config.top_grasp_height):.3f}")
    print(f"cube_pos={runtime.cube_pos}")
    print(f"hover_target_pos={runtime.hover_target_transform[:3, 3]}")
    print(f"descent_target_pos={runtime.descent_target_transform[:3, 3]}")


def _build_visual_runtime(config, runtime: HoverTaskRuntime):
    """初始化监视器与录像器。

    输入:
    - `config`：抓取任务配置。
    - `runtime`：任务运行对象。

    输出:
    - `VisualRuntime`，封装 viewer、渲染回调和视频录制器。
    """

    solver = runtime.solver
    viewer = None
    if not config.headless:
        import mujoco_viewer

        viewer = mujoco_viewer.MujocoViewer(solver.model, solver.data)

    render_callback = None
    if viewer is not None:
        marker_callback = build_viewer_marker_callback(
            viewer=viewer,
            model=solver.model,
            data=solver.data,
            target_transform=lambda: runtime.monitor_target_transform,
        )
        # 先添加 marker，再执行真正的 viewer.render，这样监视器每帧都能看到质心和目标点。
        render_callback = compose_render_callbacks(marker_callback, viewer.render)

    video_recorder = None
    if config.record_video:
        video_path = (
            config.video_path.resolve()
            if config.video_path is not None
            else (runtime.run_logger.run_dir / "grasp_recording.avi").resolve()
        )
        video_recorder = SimulationVideoRecorder(
            model=solver.model,
            data=solver.data,
            output_path=video_path,
            width=config.video_width,
            height=config.video_height,
            fps=config.video_fps,
            camera=config.video_camera,
        )
        video_recorder.capture(force=True)
        render_callback = compose_render_callbacks(render_callback, video_recorder.capture)
        print(f"video_output_path={video_recorder.output_path}")

    return VisualRuntime(
        viewer=viewer,
        render_callback=render_callback,
        video_recorder=video_recorder,
    )


def _wait_for_start_key_if_needed(config, visual_runtime: VisualRuntime):
    """在监视器打开后等待用户按键，再开始主流程。"""

    viewer = visual_runtime.viewer
    if viewer is None or config.headless or not bool(config.wait_for_start_key):
        return True

    start_key = str(config.start_key or " ")
    display_key = "Space" if start_key == " " else start_key
    print(f"viewer_ready press '{display_key}' in terminal to start")

    try:
        import msvcrt
    except ImportError:
        print("msvcrt unavailable, press Enter to start")
        if not viewer.is_alive:
            return False
        viewer.render()
        input()
        return bool(viewer.is_alive)

    while viewer.is_alive:
        viewer.render()
        if msvcrt.kbhit():
            pressed = msvcrt.getwch()
            if pressed == start_key:
                print("start_key_received")
                return True
        time.sleep(0.02)
    return False


def _refresh_cube_obstacle(config, runtime: HoverTaskRuntime):
    """刷新当前时刻的方块障碍盒。

    说明：
    - 方块是自由体，运行过程中可能轻微移动，因此每个 outer step 都要用最新位姿更新碰撞盒。
    """

    solver = runtime.solver
    cube_obstacle = get_cube_obstacle(
        solver.model,
        solver.data,
        clearance=config.cube_clearance,
        weight=config.cube_weight,
    )
    solver.controller.table_obstacles = list(solver.table_obstacles) + [cube_obstacle]


def _compute_path_progress(config, tracking_waypoints, tracking_arc_lengths, q_now, waypoint_index, path_progress_distance):
    """计算当前关节状态在全局路径上的推进进度。"""

    if tracking_waypoints.shape[0] <= 0:
        return waypoint_index, path_progress_distance, 0.0, 0.0

    path_progress_distance = project_joint_to_path_distance(
        tracking_waypoints,
        tracking_arc_lengths,
        q_now,
        previous_distance=path_progress_distance,
    )
    while waypoint_index < tracking_waypoints.shape[0]:
        waypoint_error = float(np.linalg.norm(q_now - tracking_waypoints[waypoint_index]))
        if waypoint_error >= config.waypoint_tolerance:
            break
        waypoint_index += 1
    path_remaining_distance = float(tracking_arc_lengths[-1] - path_progress_distance)
    path_terminal_error = float(np.linalg.norm(q_now - tracking_waypoints[-1]))
    return waypoint_index, path_progress_distance, path_remaining_distance, path_terminal_error


def _compute_outer_step_budget(duration, command_dt):
    """将阶段持续时间换算成 outer loop 步数。"""

    return max(1, int(np.ceil(float(duration) / max(float(command_dt), 1e-4))))


def _compute_gripper_open_target_aperture(gripper: LeftGripperHardware, open_fraction: float):
    """按张开比例换算夹爪目标开口。"""

    aperture_min, aperture_max = gripper.get_aperture_limits()
    open_fraction = float(np.clip(open_fraction, 0.0, 1.0))
    return aperture_min + open_fraction * (aperture_max - aperture_min)


def _is_gripper_open_enough(gripper: LeftGripperHardware, target_aperture: float, config):
    """判断夹爪是否已经基本张开并稳定下来。"""

    aperture = gripper.get_aperture()
    _, finger_dq = gripper.get_joint_state()
    return bool(
        aperture >= float(target_aperture) - float(config.gripper_open_aperture_tol)
        and float(np.linalg.norm(finger_dq)) <= float(config.gripper_open_velocity_tol)
    )


def _build_vertical_descent_pose_waypoints(config, runtime: HoverTaskRuntime):
    """为高位对齐后的垂直下降阶段预生成 TCP 位姿路点。"""

    descent_transforms = build_vertical_descent_transforms(
        runtime.hover_target_transform,
        runtime.descent_target_pos,
        config.descent_z_step,
    )
    return [np.asarray(item, dtype=np.float32).copy() for item in descent_transforms]


def _build_vertical_lift_pose_waypoints(config, start_transform):
    """为抓取完成后的垂直上抬阶段预生成 TCP 位姿路径点。"""

    lift_transforms = build_vertical_lift_transforms(
        start_transform,
        config.lift_delta_z,
        config.descent_z_step,
    )
    return [np.asarray(item, dtype=np.float32).copy() for item in lift_transforms]


def _advance_vertical_descent_waypoint_index(config, tcp_transform, descent_waypoint_transforms, waypoint_index):
    """根据当前 TCP 位姿推进垂直下降位姿路点索引。"""

    if waypoint_index >= len(descent_waypoint_transforms):
        return waypoint_index, True

    tcp_transform = np.asarray(tcp_transform, dtype=np.float32).reshape(4, 4)
    tcp_pos = tcp_transform[:3, 3]
    tcp_z = float(tcp_pos[2])
    z_tolerance = max(0.5 * float(config.descent_z_step), 0.002)
    pos_tolerance = max(float(config.descent_z_step), 0.004)

    while waypoint_index < len(descent_waypoint_transforms):
        waypoint_transform = np.asarray(descent_waypoint_transforms[waypoint_index], dtype=np.float32).reshape(4, 4)
        waypoint_pos = waypoint_transform[:3, 3]
        if tcp_z <= float(waypoint_pos[2]) + z_tolerance or float(np.linalg.norm(tcp_pos - waypoint_pos)) <= pos_tolerance:
            waypoint_index += 1
            continue
        break

    return waypoint_index, waypoint_index >= len(descent_waypoint_transforms)


def _advance_vertical_lift_waypoint_index(config, tcp_transform, lift_waypoint_transforms, waypoint_index):
    """根据当前 TCP 位姿推进垂直上抬位姿路径点索引。"""

    if waypoint_index >= len(lift_waypoint_transforms):
        return waypoint_index, True

    tcp_transform = np.asarray(tcp_transform, dtype=np.float32).reshape(4, 4)
    tcp_pos = tcp_transform[:3, 3]
    tcp_z = float(tcp_pos[2])
    z_tolerance = max(0.5 * float(config.descent_z_step), 0.002)
    pos_tolerance = max(float(config.descent_z_step), 0.004)

    while waypoint_index < len(lift_waypoint_transforms):
        waypoint_transform = np.asarray(lift_waypoint_transforms[waypoint_index], dtype=np.float32).reshape(4, 4)
        waypoint_pos = waypoint_transform[:3, 3]
        if tcp_z >= float(waypoint_pos[2]) - z_tolerance or float(np.linalg.norm(tcp_pos - waypoint_pos)) <= pos_tolerance:
            waypoint_index += 1
            continue
        break

    return waypoint_index, waypoint_index >= len(lift_waypoint_transforms)


def _execute_inner_loop_segment(
    config,
    runtime: HoverTaskRuntime,
    q_now,
    dq_now,
    q_target,
    target_dq,
    phase_name,
    step,
    render_callback,
):
    """执行一次 outer step 对应的内环轨迹跟踪。"""

    runtime.command_interpolator.reset(q_now, dq_now)
    trajectory_segment = runtime.command_interpolator.build_segment(
        next_q=q_target,
        next_dq=target_dq,
        duration=config.command_dt,
    )
    log_inner_step = build_inner_step_logger(runtime.run_logger, phase_name, step)
    return runtime.inner_loop.step_reference_trajectory(
        trajectory_segment,
        render_callback=render_callback,
        step_callback=log_inner_step,
    )


def _log_outer_step(
    run_logger,
    solver,
    step,
    phase_name,
    control_mode,
    q_target,
    target_dq,
    inner_debug,
    mppi_debug,
    log_target_transform,
    task_target_pos,
    task_target_rot6d,
):
    """记录一次 outer step 的外环日志并返回关键误差量。"""

    tcp_transform = get_body_transform(solver.model, solver.data, LEFT_TCP_BODY_NAME)
    tcp_pos = tcp_transform[:3, 3]
    tcp_quat = rotation_matrix_to_quaternion(tcp_transform[:3, :3])
    tcp_rot6d = _rotation_matrix_to_rot6d(tcp_transform[:3, :3])
    task_pos_err = float(np.linalg.norm(tcp_pos - task_target_pos))
    task_ori_err = float(orientation_error(tcp_rot6d, task_target_rot6d)[0])
    log_target_quat = rotation_matrix_to_quaternion(log_target_transform[:3, :3])
    log_target_rot6d = _rotation_matrix_to_rot6d(log_target_transform[:3, :3])
    log_pos_err = float(np.linalg.norm(tcp_pos - log_target_transform[:3, 3]))
    log_ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d, log_target_rot6d)[0]))

    run_logger.log_outer(
        sim_time=float(solver.data.time),
        outer_step=step,
        phase=phase_name,
        mode=control_mode,
        replan_flag=("replan" in control_mode),
        q_cmd=q_target,
        dq_cmd=target_dq,
        q_actual=inner_debug["q_after"].astype(np.float32),
        dq_actual=inner_debug["dq_after"],
        tcp_pos=tcp_pos,
        tcp_quat=tcp_quat,
        target_pos=log_target_transform[:3, 3],
        target_quat=log_target_quat,
        pos_err=log_pos_err,
        ori_err_deg=log_ori_err_deg,
        tracking_cost=mppi_debug.get("tracking_cost"),
        action_smooth_cost=mppi_debug.get("action_smooth_cost"),
        collision_safety_cost=mppi_debug.get("collision_safety_cost"),
        total_cost=mppi_debug.get("total_cost"),
    )
    return tcp_transform, tcp_pos, task_pos_err, task_ori_err


def _finalize_runtime(runtime: HoverTaskRuntime, visual_runtime: VisualRuntime):
    """执行运行结束时的统一资源清理。"""

    runtime.run_logger.close()
    try:
        plot_output_dir = generate_tracking_plots(
            run_dir=runtime.run_logger.run_dir,
            plot_dir=ROOT / "result" / "plot",
        )
        print(f"plot_output_dir={plot_output_dir}")
    except Exception as exc:
        print(f"plot_generation_failed={exc}")

    if visual_runtime.video_recorder is not None:
        try:
            visual_runtime.video_recorder.capture(force=True)
        except Exception as exc:
            print(f"video_capture_failed={exc}")
        visual_runtime.video_recorder.close()
        print(
            f"video_frames={visual_runtime.video_recorder.frame_count} "
            f"video_duration={visual_runtime.video_recorder.duration_seconds:.3f}s "
            f"video_path={visual_runtime.video_recorder.output_path}"
        )

    runtime.solver.close()

def _legacy_main(config: HoverRunnerConfig | None = None):
    """执行左臂上方抓取点跟踪任务。

    输入:
    - `config`：运行配置对象；为空时使用默认配置。

    输出:
    - 运行结束后的结果目录、日志和可选视频结果。
    """

    config = DEFAULT_HOVER_RUN_CONFIG if config is None else config
    if config.seed is not None:
        np.random.seed(config.seed)

    runtime = _build_task_runtime(config)
    solver = runtime.solver
    inner_loop = runtime.inner_loop
    gripper = runtime.gripper
    run_logger = runtime.run_logger
    final_target_transform = runtime.final_target_transform
    final_target_pos = runtime.final_target_pos
    final_target_rot6d = runtime.final_target_rot6d
    visual_runtime = VisualRuntime(viewer=None, render_callback=None, video_recorder=None)

    try:
        print(f"csv_log_dir={run_logger.run_dir}")
        _print_target_summary(config, runtime)
        for obstacle in solver.table_obstacles:
            obstacle.clearance = float(config.table_clearance)
            obstacle.weight = float(config.table_weight)

        # 先用 RRT 找到一条从初始关节状态通向上方抓取点的安全路径，
        # 外环后续再切到带 IK 锚点的 pose MPPI 做末端收敛。
        planning_context = _build_global_planning_context(config, runtime)
        collision_checker = planning_context.collision_checker
        tracking_waypoints = planning_context.tracking_waypoints
        tracking_arc_lengths = planning_context.tracking_arc_lengths
        pose_alignment_cost = planning_context.pose_alignment_cost
        joint_tracking_cost = planning_context.joint_tracking_cost
        target_ik_q = planning_context.target_ik_q
        target_ik_debug = planning_context.target_ik_debug
        _print_global_planning_summary(config, planning_context)

        # 初始化为 pose cost；真正进入 joint_track 时会动态切到 joint tracking cost。
        solver.set_target_transform(final_target_transform)
        solver.set_target_joint(None)
        solver.set_cost_evaluator(pose_alignment_cost)
        solver.reset_nominal()
        q_solution = solver.get_current_q()
        # 下面这些变量描述“外环当前处于什么阶段、上一次规划结果是什么、是否已经进入保持状态”。
        # 统一放在一起初始化，能更容易看清主循环依赖的状态机。
        best_q = q_solution.copy()
        best_pos_err = np.inf
        best_ori_err = np.inf
        history = []
        hold_target_q = None
        hold_steps_remaining = 0
        waypoint_index = 0
        active_mode = "pose"
        pose_stage_active = False
        pose_anchor_q = None
        pose_anchor_debug = None
        pose_anchor_refine_level = 0
        cached_q_target = None
        cached_mppi_debug = {"best_cost": np.nan, "cost_profile": "idle"}
        path_progress_distance = 0.0
        command_q_target_prev = None
        last_replan_step = -max(config.mppi_replan_stride, 1)
        gripper_open_stage_active = False
        gripper_open_completed = False
        gripper_open_steps_remaining = 0
        gripper_open_hold_q = None
        gripper_open_target_aperture = _compute_gripper_open_target_aperture(
            gripper,
            config.gripper_open_fraction,
        )
        gripper_open_step_budget = _compute_outer_step_budget(
            config.gripper_open_duration,
            config.command_dt,
        )
        pos_tol = float(config.pose_hold_pos_tol)
        ori_tol = np.deg2rad(float(config.pose_hold_ori_tol_deg))
        visual_runtime = _build_visual_runtime(config, runtime)
        viewer = visual_runtime.viewer
        render_callback = visual_runtime.render_callback
        if not _wait_for_start_key_if_needed(config, visual_runtime):
            return

        for step in range(config.steps):
            if viewer is not None and not viewer.is_alive:
                break

            _refresh_cube_obstacle(config, runtime)

            q_now = solver.get_current_q()
            dq_now = solver.data.qvel[inner_loop.ids["dof_indices"]].copy()
            tcp_transform_now = get_body_transform(solver.model, solver.data, LEFT_TCP_BODY_NAME)
            pos_err_now = float(np.linalg.norm(tcp_transform_now[:3, 3] - final_target_pos))
            tcp_rot6d_now = np.concatenate([tcp_transform_now[:3, 0], tcp_transform_now[:3, 1]], axis=0)[None, :]
            ori_err_now = float(orientation_error(tcp_rot6d_now, final_target_rot6d)[0])
            ori_err_now_deg = float(np.degrees(ori_err_now))
            waypoint_index, path_progress_distance, path_remaining_distance, path_terminal_error = _compute_path_progress(
                config,
                tracking_waypoints,
                tracking_arc_lengths,
                q_now,
                waypoint_index,
                path_progress_distance,
            )
            # RRT 终点切换既考虑“离散路点索引是否走完”，也考虑“沿路径投影是否已经到末端”。
            # 这样即使最后一个关节路点还存在小残差，也能把剩余误差交给后续 pose-align 处理。
            path_tracking_finished = (
                tracking_waypoints.shape[0] <= 0
                or waypoint_index >= tracking_waypoints.shape[0]
                or path_remaining_distance <= 1e-6
                or path_terminal_error <= float(config.waypoint_tolerance)
            )

            # 第一层分支：如果已经进入 hold 阶段，则不再重规划，只维持当前最好解。
            if hold_steps_remaining > 0:
                q_target = hold_target_q.copy()
                target_dq = np.zeros(7, dtype=np.float64)
                mppi_debug = {"best_cost": np.nan, "cost_profile": "hold"}
                phase_name = "hold"
                control_mode = "hold"
                log_target_transform = predict_tcp_transform_from_q(solver.predictor, q_target)
            elif path_tracking_finished and not pose_stage_active and not gripper_open_completed:
                # 到达 RRT 路径终点后，先原地稳定打开夹爪，再切入 pose-align 做末端精修。
                if not gripper_open_stage_active:
                    gripper_open_stage_active = True
                    gripper_open_steps_remaining = gripper_open_step_budget
                    gripper_open_hold_q = q_now.copy()
                    active_mode = "gripper_open"
                    cached_q_target = None
                    command_q_target_prev = None
                    print(
                        "stage_switch=gripper_open "
                        f"hold_steps={gripper_open_steps_remaining} "
                        f"target_aperture={gripper_open_target_aperture:.4f}"
                    )

                q_target = gripper_open_hold_q.copy()
                target_dq = np.zeros(7, dtype=np.float64)
                mppi_debug = {"best_cost": np.nan, "cost_profile": "gripper_open"}
                phase_name = "gripper_open"
                control_mode = f"open_gripper[{max(gripper_open_steps_remaining, 0):02d}]"
                log_target_transform = predict_tcp_transform_from_q(solver.predictor, q_target)
            else:
                should_replan = False
                # 模态切换点就是抓取点，因此只要还没有跟踪到全局路径终点，
                # 外环就继续保持在 joint_track 模态。
                use_joint_tracking = (
                    tracking_waypoints.shape[0] > 0
                    and waypoint_index < tracking_waypoints.shape[0]
                )
                if pose_stage_active or gripper_open_completed:
                    use_joint_tracking = False
                if use_joint_tracking:
                    solver.controller.num_samples = int(config.samples)
                    solver.controller.num_iterations = int(config.iterations)
                    solver.controller.delta_q_limit[:] = float(config.delta_q_limit)
                    solver.controller.noise_sigma[:] = float(config.noise_sigma)
                    base_spacing = max(float(config.waypoint_spacing), 1e-4)
                    waypoint_lookahead_distance = path_progress_distance + float(config.waypoint_lookahead) * base_spacing
                    path_command_distance = path_progress_distance + float(config.path_command_lookahead_scale) * base_spacing
                    waypoint_target = sample_joint_path_at_distance(
                        tracking_waypoints,
                        tracking_arc_lengths,
                        waypoint_lookahead_distance,
                    )
                    path_command_target = sample_joint_path_at_distance(
                        tracking_waypoints,
                        tracking_arc_lengths,
                        path_command_distance,
                    )
                    preview_path = np.stack(
                        [
                            sample_joint_path_at_distance(
                                tracking_waypoints,
                                tracking_arc_lengths,
                                path_progress_distance + base_spacing * float(sample_idx + 1),
                            )
                            for sample_idx in range(solver.controller.horizon)
                        ],
                        axis=0,
                    ).astype(np.float32)
                    if active_mode != "joint":
                        # 第一次进入 joint_track 时重置 nominal，避免沿用 pose_align 的采样分布。
                        solver.set_cost_evaluator(joint_tracking_cost)
                        solver.set_target_joint(waypoint_target)
                        solver.reset_nominal()
                        active_mode = "joint"
                        pose_stage_active = False
                        pose_anchor_q = None
                        pose_anchor_debug = None
                        pose_anchor_refine_level = 0
                        command_q_target_prev = None
                        should_replan = True
                    else:
                        solver.set_target_joint(waypoint_target)
                    solver.prime_nominal_from_joint_path(q_now, preview_path)
                    phase_name = "joint_track"
                    progress_ratio = 0.0 if tracking_arc_lengths[-1] <= 1e-8 else path_progress_distance / float(tracking_arc_lengths[-1])
                    control_mode = f"joint_path[{100.0 * progress_ratio:05.1f}%]"
                    replan_stride = max(config.mppi_replan_stride, 1)
                    target_filter = float(config.path_progress_filter)
                    dq_schedule_metric = pos_err_now
                    q_error_gain = float(config.q_error_dq_gain)
                    dq_max_far = float(config.dq_max_far)
                    dq_max_near = float(config.dq_max_near)
                    dq_pt1_tau = float(config.dq_pt1_tau)
                    dq_acc_limit = float(config.dq_acc_limit)
                    dq_far_threshold = float(config.far_pos_threshold)
                    dq_near_threshold = float(config.near_pos_threshold)
                    log_target_transform = predict_tcp_transform_from_q(solver.predictor, waypoint_target)
                    # 不是每个 outer step 都做一次 MPPI 重规划，缓存结果可以显著减轻预测器负担。
                    if step - last_replan_step >= replan_stride:
                        should_replan = True
                    if cached_q_target is None:
                        should_replan = True

                    # 第二层分支：判断本周期是执行新的 MPPI 重规划，还是复用上一次缓存的关节目标。
                    if should_replan:
                        q_target, mppi_debug = solver.plan_next_joint_target(q_now)
                        q_target = q_now + float(config.q_blend) * (q_target - q_now)
                        q_target = (
                            float(config.path_follow_weight) * path_command_target
                            + (1.0 - float(config.path_follow_weight)) * q_target
                        )
                        q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                        cached_q_target = q_target.copy()
                        cached_mppi_debug = dict(mppi_debug)
                        last_replan_step = step
                        control_mode = f"{control_mode}|replan"
                    else:
                        q_target = (
                            float(config.path_follow_weight) * path_command_target
                            + (1.0 - float(config.path_follow_weight)) * cached_q_target
                        )
                        q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                        cached_q_target = q_target.copy()
                        mppi_debug = dict(cached_mppi_debug)
                        mppi_debug["cost_profile"] = f"{mppi_debug['cost_profile']}_cached"
                        control_mode = f"{control_mode}|cached"
                else:
                    if active_mode != "pose":
                        # 刚切入 pose-align 时，把高精度 IK 关节解作为 MPPI 锚点，
                        # 让 rollout 在向目标 TCP 收敛的同时尽量贴近这组高质量关节解。
                        pose_anchor_q = target_ik_q.copy()
                        pose_anchor_debug = dict(target_ik_debug)
                        print(
                            "pose_anchor_entry "
                            f"target_ik_pos_err={pose_anchor_debug['best_pos_err']:.4f} "
                            f"target_ik_ori_err={pose_anchor_debug['best_ori_err_deg']:.2f}deg "
                            f"collision_free={pose_anchor_debug['collision_free']} "
                            f"pipeline={pose_anchor_debug['pipeline']}"
                        )
                        pose_anchor_refine_level = 0
                        active_mode = "pose"
                        pose_stage_active = True
                        cached_q_target = None
                        cached_mppi_debug = {"best_cost": np.nan, "cost_profile": "pose_alignment"}
                        command_q_target_prev = None
                        last_replan_step = -max(config.pose_replan_stride, 1)
                        solver.controller.num_samples = int(config.pose_samples)
                        solver.controller.num_iterations = int(config.pose_iterations)
                        solver.controller.delta_q_limit[:] = float(config.pose_delta_q_limit)
                        solver.controller.noise_sigma[:] = float(config.pose_noise_sigma)
                        solver.set_cost_evaluator(pose_alignment_cost)
                        solver.set_target_transform(final_target_transform)
                        solver.set_target_joint(pose_anchor_q)
                        solver.reset_nominal()
                        solver.prime_nominal_towards_joint(q_now, pose_anchor_q)
                    else:
                        desired_pose_anchor_refine_level = 0
                        if pos_err_now < 0.030 or (pos_err_now < 0.036 and ori_err_now_deg < 5.2):
                            desired_pose_anchor_refine_level = 1
                        if pos_err_now < 0.018 or (pos_err_now < 0.024 and ori_err_now_deg < 3.4):
                            desired_pose_anchor_refine_level = 2
                        if desired_pose_anchor_refine_level > pose_anchor_refine_level:
                            refine_stage_name = "refine_close" if desired_pose_anchor_refine_level == 1 else "precision"
                            pose_anchor_q, pose_anchor_debug = solve_high_precision_pose_ik(
                                predictor=solver.predictor,
                                target_transform=final_target_transform,
                                q_mins=solver.q_mins,
                                q_maxs=solver.q_maxs,
                                init_q=q_now,
                                collision_checker=collision_checker,
                                candidate_qs=[target_ik_q, pose_anchor_q],
                            )
                            print(
                                f"pose_anchor_{refine_stage_name} "
                                f"target_ik_pos_err={pose_anchor_debug['best_pos_err']:.4f} "
                                f"target_ik_ori_err={pose_anchor_debug['best_ori_err_deg']:.2f}deg "
                                f"collision_free={pose_anchor_debug['collision_free']} "
                                f"pipeline={pose_anchor_debug['pipeline']}"
                            )
                            pose_anchor_refine_level = desired_pose_anchor_refine_level
                            solver.set_target_joint(pose_anchor_q)
                            solver.reset_nominal()
                            solver.prime_nominal_towards_joint(q_now, pose_anchor_q)
                            cached_q_target = None
                            cached_mppi_debug = {"best_cost": np.nan, "cost_profile": "pose_alignment"}
                            command_q_target_prev = None
                    solver.controller.num_samples = int(config.pose_samples)
                    solver.controller.num_iterations = int(config.pose_iterations)
                    solver.controller.delta_q_limit[:] = float(config.pose_delta_q_limit)
                    solver.controller.noise_sigma[:] = float(config.pose_noise_sigma)
                    solver.set_cost_evaluator(pose_alignment_cost)
                    solver.set_target_transform(final_target_transform)
                    solver.set_target_joint(pose_anchor_q)

                    should_replan = False
                    replan_stride = max(config.pose_replan_stride, 1)
                    if step - last_replan_step >= replan_stride:
                        should_replan = True
                    if cached_q_target is None:
                        should_replan = True

                    if should_replan:
                        q_target, mppi_debug = solver.plan_next_joint_target(q_now)
                        q_target = q_now + float(config.q_blend) * (q_target - q_now)
                        q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                        cached_q_target = q_target.copy()
                        cached_mppi_debug = dict(mppi_debug)
                        last_replan_step = step
                        control_mode = "pose_mppi|replan"
                    else:
                        q_target = cached_q_target.copy()
                        mppi_debug = dict(cached_mppi_debug)
                        mppi_debug["cost_profile"] = f"{mppi_debug['cost_profile']}_cached"
                        control_mode = "pose_mppi|cached"

                    dq_schedule_metric = pos_err_now
                    phase_name = "pose_align"
                    target_filter = float(config.pose_target_filter)
                    q_error_gain = float(config.pose_q_error_dq_gain)
                    dq_max_far = float(config.pose_dq_max_far)
                    dq_max_near = float(config.pose_dq_max_near)
                    dq_pt1_tau = float(config.pose_dq_pt1_tau)
                    dq_acc_limit = float(config.pose_dq_acc_limit)
                    dq_far_threshold = float(config.far_pos_threshold)
                    dq_near_threshold = float(config.near_pos_threshold)
                    log_target_transform = final_target_transform.copy()

                if command_q_target_prev is None:
                    command_q_target_prev = q_target.copy()
                else:
                    q_target = (
                        target_filter * q_target
                        + (1.0 - target_filter) * command_q_target_prev
                    )
                    q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                    command_q_target_prev = q_target.copy()
                # 无论 joint_track 还是 pose_align，最终都统一映射成 inner loop 可执行的 q/dq 参考。
                target_dq = compute_target_dq_schedule(
                    pos_err_now=dq_schedule_metric,
                    q_now=q_now,
                    dq_now=dq_now,
                    q_target=q_target,
                    command_dt=config.command_dt,
                    far_pos_threshold=dq_far_threshold,
                    near_pos_threshold=dq_near_threshold,
                    q_error_gain=q_error_gain,
                    dq_max_far=dq_max_far,
                    dq_max_near=dq_max_near,
                    dq_pt1_tau=dq_pt1_tau,
                    dq_acc_limit=dq_acc_limit,
                )
            if gripper_open_stage_active or gripper_open_completed or phase_name == "pose_align":
                # 夹爪位置执行器与关节力矩执行器互不冲突，这里持续发送开爪命令，
                # 让 pose-align 阶段也保持开爪状态，避免末端对齐时夹爪回弹。
                gripper.open_with_force(config.gripper_open_force, config.command_dt)
            # 外环只负责给出本周期的 q/dq 目标；真正的轨迹跟踪交给内环完成。
            inner_debug = _execute_inner_loop_segment(
                config=config,
                runtime=runtime,
                q_now=q_now,
                dq_now=dq_now,
                q_target=q_target,
                target_dq=target_dq,
                phase_name=phase_name,
                step=step,
                render_callback=render_callback,
            )

            q_solution = inner_debug["q_after"].astype(np.float32)
            _, _, final_pos_err, final_ori_err = _log_outer_step(
                run_logger=run_logger,
                solver=solver,
                step=step,
                phase_name=phase_name,
                control_mode=control_mode,
                q_target=q_target,
                target_dq=target_dq,
                inner_debug=inner_debug,
                mppi_debug=mppi_debug,
                log_target_transform=log_target_transform,
                final_target_pos=final_target_pos,
                final_target_rot6d=final_target_rot6d,
            )

            history.append(
                {
                    "step": step,
                    "phase": phase_name,
                    "q": q_solution.copy(),
                    "torque": inner_debug["torque"].copy(),
                    "final_pos_err": final_pos_err,
                    "final_ori_err_deg": float(np.degrees(final_ori_err)),
                    "best_cost": mppi_debug["best_cost"],
                }
            )

            relevant_contacts = get_relevant_contacts(solver.model, solver.data)
            if relevant_contacts and (config.log_contacts or config.stop_on_contact):
                for pair, dist in relevant_contacts:
                    print(f"contact step={step:03d} pair={pair} dist={dist:.6f}")
                if config.stop_on_contact:
                    print("Stopping early because a relevant contact was detected.")
                    break

            print(
                f"step={step:03d} phase={phase_name} mode={control_mode} "
                f"phase_pos_err={final_pos_err:.4f} final_pos_err={final_pos_err:.4f} "
                f"final_ori_err={np.degrees(final_ori_err):.2f}deg "
                f"best_cost={mppi_debug['best_cost']:.3f} profile={mppi_debug['cost_profile']} "
                f"torque={inner_debug['torque']}"
            )

            # 记录当前找到的最佳上方抓取点解，供最终输出使用。
            if final_pos_err + 0.2 * final_ori_err < best_pos_err + 0.2 * best_ori_err:
                best_q = q_solution.copy()
                best_pos_err = final_pos_err
                best_ori_err = final_ori_err

            # 当末端连续若干步满足目标精度时，进入短暂 hold 阶段，减少瞬时误差导致的提前退出。
            if hold_steps_remaining > 0:
                hold_steps_remaining -= 1
                if hold_steps_remaining <= 0:
                    break
            elif phase_name == "gripper_open":
                gripper_open_steps_remaining = max(gripper_open_steps_remaining - 1, 0)
                gripper_open_ready = _is_gripper_open_enough(
                    gripper,
                    gripper_open_target_aperture,
                    config,
                )
                # 开爪阶段至少保持设定时长，并且要等实际开度接近全开后才切入 pose-align。
                if gripper_open_steps_remaining <= 0 and gripper_open_ready:
                    gripper_open_stage_active = False
                    gripper_open_completed = True
                    cached_q_target = None
                    command_q_target_prev = None
                    print(
                        "stage_switch=pose_align "
                        f"opened_aperture={gripper.get_aperture():.4f}"
                    )
            elif final_pos_err < pos_tol and final_ori_err < ori_tol:
                hold_target_q = q_solution.copy()
                hold_steps_remaining = max(config.hold_steps - 1, 0)
                if hold_steps_remaining <= 0:
                    break

        debug = {
            "best_pos_err": float(best_pos_err),
            "best_ori_err_deg": float(np.degrees(best_ori_err)),
            "history": history,
        }

        print("target_transform=")
        print(final_target_transform)
        print("q_solution=", best_q)
        print(f"best_pos_err={debug['best_pos_err']:.6f} m")
        print(f"best_ori_err_deg={debug['best_ori_err_deg']:.3f} deg")

        if visual_runtime.video_recorder is not None:
            visual_runtime.video_recorder.capture(force=True)

        if viewer is not None:
            inner_loop.clear_torque()
            while viewer.is_alive:
                viewer.render()
                time.sleep(0.02)
            viewer.close()
    finally:
        _finalize_runtime(runtime, visual_runtime)


def main(config: HoverRunnerConfig | None = None):
    """执行左臂高位抓取后继续垂直下降到质心并闭爪的任务。"""
    config = DEFAULT_HOVER_RUN_CONFIG if config is None else config
    if config.seed is not None:
        np.random.seed(config.seed)

    runtime = _build_task_runtime(config)
    solver = runtime.solver
    inner_loop = runtime.inner_loop
    gripper = runtime.gripper
    run_logger = runtime.run_logger
    hover_target_transform = runtime.hover_target_transform
    hover_target_pos = runtime.hover_target_pos
    hover_target_rot6d = runtime.hover_target_rot6d
    descent_target_transform = runtime.descent_target_transform
    descent_target_pos = runtime.descent_target_pos
    descent_target_rot6d = runtime.descent_target_rot6d
    visual_runtime = VisualRuntime(viewer=None, render_callback=None, video_recorder=None)

    try:
        print(f"csv_log_dir={run_logger.run_dir}")
        _print_target_summary(config, runtime)
        for obstacle in solver.table_obstacles:
            obstacle.clearance = float(config.table_clearance)
            obstacle.weight = float(config.table_weight)

        planning_context = _build_global_planning_context(config, runtime)
        collision_checker = planning_context.collision_checker
        tracking_waypoints = planning_context.tracking_waypoints
        tracking_arc_lengths = planning_context.tracking_arc_lengths
        pose_alignment_cost = planning_context.pose_alignment_cost
        joint_tracking_cost = planning_context.joint_tracking_cost
        vertical_descent_cost = planning_context.vertical_descent_cost
        vertical_lift_cost = planning_context.vertical_lift_cost
        target_ik_q = planning_context.target_ik_q
        target_ik_debug = planning_context.target_ik_debug
        _print_global_planning_summary(config, planning_context)

        solver.set_target_transform(hover_target_transform)
        solver.set_target_joint(None)
        solver.set_cost_evaluator(pose_alignment_cost)
        solver.reset_nominal()

        q_solution = solver.get_current_q()
        best_q = q_solution.copy()
        best_pos_err = np.inf
        best_ori_err = np.inf
        history = []

        stage = "joint_track"
        active_mode = "idle"
        cached_q_target = None
        cached_mppi_debug = {"best_cost": np.nan, "cost_profile": "idle"}
        command_q_target_prev = None
        last_replan_step = -max(config.mppi_replan_stride, 1)

        waypoint_index = 0
        path_progress_distance = 0.0

        pose_anchor_q = None
        pose_anchor_debug = None
        pose_anchor_refine_level = 0

        gripper_open_steps_remaining = _compute_outer_step_budget(
            config.gripper_open_duration,
            config.command_dt,
        )
        gripper_open_hold_q = None
        gripper_open_target_aperture = _compute_gripper_open_target_aperture(
            gripper,
            config.gripper_open_fraction,
        )

        descent_waypoint_transforms = []
        descent_waypoint_index = 0
        descent_nominal_seed_delta = None
        lift_waypoint_transforms = []
        lift_waypoint_index = 0
        lift_target_transform = None
        lift_target_pos = None
        lift_target_rot6d = None
        lift_nominal_seed_delta = None

        gripper_close_hold_q = None
        gripper_close_steps_remaining = 0

        hover_pos_tol = float(config.pose_hold_pos_tol)
        hover_ori_tol = np.deg2rad(float(config.pose_hold_ori_tol_deg))
        descent_pos_tol = float(config.descent_hold_pos_tol)
        descent_ori_tol = np.deg2rad(float(config.descent_hold_ori_tol_deg))
        lift_pos_tol = float(config.lift_hold_pos_tol)
        lift_ori_tol = np.deg2rad(float(config.lift_hold_ori_tol_deg))

        visual_runtime = _build_visual_runtime(config, runtime)
        viewer = visual_runtime.viewer
        render_callback = visual_runtime.render_callback
        if not _wait_for_start_key_if_needed(config, visual_runtime):
            return

        for step in range(config.steps):
            if viewer is not None and not viewer.is_alive:
                break

            _refresh_cube_obstacle(config, runtime)

            q_now = solver.get_current_q()
            dq_now = solver.data.qvel[inner_loop.ids["dof_indices"]].copy()
            tcp_transform_now = get_body_transform(solver.model, solver.data, LEFT_TCP_BODY_NAME)
            tcp_rot6d_now = np.concatenate([tcp_transform_now[:3, 0], tcp_transform_now[:3, 1]], axis=0)[None, :]
            hover_pos_err_now = float(np.linalg.norm(tcp_transform_now[:3, 3] - hover_target_pos))
            hover_ori_err_now = float(orientation_error(tcp_rot6d_now, hover_target_rot6d)[0])
            hover_ori_err_now_deg = float(np.degrees(hover_ori_err_now))
            descent_pos_err_now = float(np.linalg.norm(tcp_transform_now[:3, 3] - descent_target_pos))
            descent_ori_err_now = float(orientation_error(tcp_rot6d_now, descent_target_rot6d)[0])
            if lift_target_pos is not None and lift_target_rot6d is not None:
                lift_pos_err_now = float(np.linalg.norm(tcp_transform_now[:3, 3] - lift_target_pos))
                lift_ori_err_now = float(orientation_error(tcp_rot6d_now, lift_target_rot6d)[0])
            else:
                lift_pos_err_now = np.inf
                lift_ori_err_now = np.inf

            waypoint_index, path_progress_distance, path_remaining_distance, path_terminal_error = _compute_path_progress(
                config,
                tracking_waypoints,
                tracking_arc_lengths,
                q_now,
                waypoint_index,
                path_progress_distance,
            )
            path_tracking_finished = (
                tracking_waypoints.shape[0] <= 0
                or waypoint_index >= tracking_waypoints.shape[0]
                or path_remaining_distance <= 1e-6
                or path_terminal_error <= float(config.waypoint_tolerance)
            )

            if stage == "vertical_descent":
                descent_waypoint_index, _ = _advance_vertical_descent_waypoint_index(
                    config,
                    tcp_transform_now,
                    descent_waypoint_transforms,
                    descent_waypoint_index,
                )
            elif stage == "vertical_lift":
                lift_waypoint_index, _ = _advance_vertical_lift_waypoint_index(
                    config,
                    tcp_transform_now,
                    lift_waypoint_transforms,
                    lift_waypoint_index,
                )

            while True:
                transitioned = False
                if stage == "joint_track" and path_tracking_finished:
                    stage = "gripper_open"
                    gripper_open_hold_q = q_now.copy()
                    cached_q_target = None
                    command_q_target_prev = None
                    active_mode = "gripper_open"
                    print(
                        "stage_switch=gripper_open "
                        f"hold_steps={gripper_open_steps_remaining} "
                        f"target_aperture={gripper_open_target_aperture:.4f}"
                    )
                    transitioned = True
                elif (
                    stage == "gripper_open"
                    and gripper_open_steps_remaining <= 0
                    and _is_gripper_open_enough(gripper, gripper_open_target_aperture, config)
                ):
                    stage = "pose_align_high"
                    cached_q_target = None
                    command_q_target_prev = None
                    active_mode = "idle"
                    last_replan_step = -max(config.pose_replan_stride, 1)
                    print(
                        "stage_switch=pose_align_high "
                        f"opened_aperture={gripper.get_aperture():.4f}"
                    )
                    transitioned = True
                elif stage == "pose_align_high" and hover_pos_err_now < hover_pos_tol and hover_ori_err_now < hover_ori_tol:
                    descent_waypoint_transforms = _build_vertical_descent_pose_waypoints(config, runtime)
                    descent_waypoint_index = 0
                    if command_q_target_prev is not None:
                        descent_nominal_seed_delta = (command_q_target_prev - q_now).astype(np.float32)
                    elif cached_q_target is not None:
                        descent_nominal_seed_delta = (cached_q_target - q_now).astype(np.float32)
                    else:
                        descent_nominal_seed_delta = None
                    cached_q_target = None
                    command_q_target_prev = None
                    active_mode = "idle"
                    last_replan_step = -1
                    stage = "vertical_descent"
                    print(
                        "stage_switch=vertical_descent "
                        f"waypoints={len(descent_waypoint_transforms)}"
                    )
                    transitioned = True
                elif stage == "vertical_descent" and descent_pos_err_now < descent_pos_tol and descent_ori_err_now < descent_ori_tol:
                    stage = "gripper_close"
                    gripper_close_hold_q = q_now.copy()
                    gripper_close_steps_remaining = int(config.gripper_close_steps)
                    cached_q_target = None
                    command_q_target_prev = None
                    active_mode = "gripper_close"
                    print(
                        "stage_switch=gripper_close "
                        f"hold_steps={gripper_close_steps_remaining} "
                        f"descent_pos_err={descent_pos_err_now:.4f} "
                        f"descent_ori_err_deg={np.degrees(descent_ori_err_now):.2f}"
                    )
                    transitioned = True
                elif stage == "gripper_close" and gripper_close_steps_remaining <= 0:
                    lift_start_transform = tcp_transform_now.copy()
                    lift_waypoint_transforms = _build_vertical_lift_pose_waypoints(config, lift_start_transform)
                    if len(lift_waypoint_transforms) <= 0:
                        break
                    lift_waypoint_index = 0
                    lift_target_transform = lift_waypoint_transforms[-1].copy()
                    lift_target_pos, lift_target_rot6d = transform_to_pos_rot6d(lift_target_transform)
                    if command_q_target_prev is not None:
                        lift_nominal_seed_delta = (command_q_target_prev - q_now).astype(np.float32)
                    elif cached_q_target is not None:
                        lift_nominal_seed_delta = (cached_q_target - q_now).astype(np.float32)
                    else:
                        lift_nominal_seed_delta = None
                    cached_q_target = None
                    command_q_target_prev = None
                    active_mode = "idle"
                    last_replan_step = -1
                    stage = "vertical_lift"
                    print(
                        "stage_switch=vertical_lift "
                        f"waypoints={len(lift_waypoint_transforms)} "
                        f"target_z={lift_target_transform[2, 3]:.4f}"
                    )
                    transitioned = True
                if not transitioned:
                    break

            if stage == "vertical_lift" and lift_target_pos is not None:
                if lift_pos_err_now < lift_pos_tol and lift_ori_err_now < lift_ori_tol:
                    break

            target_filter = None
            dq_schedule_metric = None
            q_error_gain = None
            dq_max_far = None
            dq_max_near = None
            dq_pt1_tau = None
            dq_acc_limit = None
            dq_far_threshold = None
            dq_near_threshold = None

            if stage == "joint_track":
                solver.controller.num_samples = int(config.samples)
                solver.controller.num_iterations = int(config.iterations)
                solver.controller.delta_q_limit[:] = float(config.delta_q_limit)
                solver.controller.noise_sigma[:] = float(config.noise_sigma)
                base_spacing = max(float(config.waypoint_spacing), 1e-4)
                waypoint_lookahead_distance = path_progress_distance + float(config.waypoint_lookahead) * base_spacing
                path_command_distance = path_progress_distance + float(config.path_command_lookahead_scale) * base_spacing
                waypoint_target = sample_joint_path_at_distance(
                    tracking_waypoints,
                    tracking_arc_lengths,
                    waypoint_lookahead_distance,
                )
                path_command_target = sample_joint_path_at_distance(
                    tracking_waypoints,
                    tracking_arc_lengths,
                    path_command_distance,
                )
                preview_path = np.stack(
                    [
                        sample_joint_path_at_distance(
                            tracking_waypoints,
                            tracking_arc_lengths,
                            path_progress_distance + base_spacing * float(sample_idx + 1),
                        )
                        for sample_idx in range(solver.controller.horizon)
                    ],
                    axis=0,
                ).astype(np.float32)
                if active_mode != "joint_track":
                    solver.set_cost_evaluator(joint_tracking_cost)
                    solver.reset_nominal()
                    active_mode = "joint_track"
                    cached_q_target = None
                    command_q_target_prev = None
                solver.set_target_transform(hover_target_transform)
                solver.set_target_joint(waypoint_target)
                solver.prime_nominal_from_joint_path(q_now, preview_path)
                phase_name = "joint_track"
                progress_ratio = 0.0 if tracking_arc_lengths[-1] <= 1e-8 else path_progress_distance / float(tracking_arc_lengths[-1])
                control_mode = f"joint_path[{100.0 * progress_ratio:05.1f}%]"
                target_filter = float(config.path_progress_filter)
                dq_schedule_metric = hover_pos_err_now
                q_error_gain = float(config.q_error_dq_gain)
                dq_max_far = float(config.dq_max_far)
                dq_max_near = float(config.dq_max_near)
                dq_pt1_tau = float(config.dq_pt1_tau)
                dq_acc_limit = float(config.dq_acc_limit)
                dq_far_threshold = float(config.far_pos_threshold)
                dq_near_threshold = float(config.near_pos_threshold)
                log_target_transform = predict_tcp_transform_from_q(solver.predictor, waypoint_target)
                task_target_pos = hover_target_pos
                task_target_rot6d = hover_target_rot6d
                should_replan = cached_q_target is None or step - last_replan_step >= max(config.mppi_replan_stride, 1)
                if should_replan:
                    q_target, mppi_debug = solver.plan_next_joint_target(q_now)
                    q_target = q_now + float(config.q_blend) * (q_target - q_now)
                    q_target = (
                        float(config.path_follow_weight) * path_command_target
                        + (1.0 - float(config.path_follow_weight)) * q_target
                    )
                    q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                    cached_q_target = q_target.copy()
                    cached_mppi_debug = dict(mppi_debug)
                    last_replan_step = step
                    control_mode = f"{control_mode}|replan"
                else:
                    q_target = (
                        float(config.path_follow_weight) * path_command_target
                        + (1.0 - float(config.path_follow_weight)) * cached_q_target
                    )
                    q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                    cached_q_target = q_target.copy()
                    mppi_debug = dict(cached_mppi_debug)
                    mppi_debug["cost_profile"] = f"{mppi_debug['cost_profile']}_cached"
                    control_mode = f"{control_mode}|cached"
            elif stage == "gripper_open":
                q_target = gripper_open_hold_q.copy()
                target_dq = np.zeros(7, dtype=np.float64)
                mppi_debug = {"best_cost": np.nan, "cost_profile": "gripper_open"}
                phase_name = "gripper_open"
                control_mode = f"open_gripper[{max(gripper_open_steps_remaining, 0):02d}]"
                log_target_transform = hover_target_transform.copy()
                task_target_pos = hover_target_pos
                task_target_rot6d = hover_target_rot6d
            elif stage == "pose_align_high":
                if pose_anchor_q is None or active_mode != "pose_align_high":
                    pose_anchor_q = target_ik_q.copy()
                    pose_anchor_debug = dict(target_ik_debug)
                    pose_anchor_refine_level = 0
                    print(
                        "pose_anchor_entry "
                        f"target_ik_pos_err={pose_anchor_debug['best_pos_err']:.4f} "
                        f"target_ik_ori_err={pose_anchor_debug['best_ori_err_deg']:.2f}deg "
                        f"collision_free={pose_anchor_debug['collision_free']} "
                        f"pipeline={pose_anchor_debug['pipeline']}"
                    )
                    solver.set_cost_evaluator(pose_alignment_cost)
                    solver.set_target_transform(hover_target_transform)
                    solver.set_target_joint(pose_anchor_q)
                    solver.reset_nominal()
                    solver.prime_nominal_towards_joint(q_now, pose_anchor_q)
                    active_mode = "pose_align_high"
                    cached_q_target = None
                    cached_mppi_debug = {"best_cost": np.nan, "cost_profile": "pose_alignment"}
                    command_q_target_prev = None
                    last_replan_step = -max(config.pose_replan_stride, 1)
                else:
                    desired_pose_anchor_refine_level = 0
                    if hover_pos_err_now < 0.030 or (hover_pos_err_now < 0.036 and hover_ori_err_now_deg < 5.2):
                        desired_pose_anchor_refine_level = 1
                    if hover_pos_err_now < 0.018 or (hover_pos_err_now < 0.024 and hover_ori_err_now_deg < 3.4):
                        desired_pose_anchor_refine_level = 2
                    if desired_pose_anchor_refine_level > pose_anchor_refine_level:
                        refine_stage_name = "refine_close" if desired_pose_anchor_refine_level == 1 else "precision"
                        pose_anchor_q, pose_anchor_debug = solve_high_precision_pose_ik(
                            predictor=solver.predictor,
                            target_transform=hover_target_transform,
                            q_mins=solver.q_mins,
                            q_maxs=solver.q_maxs,
                            init_q=q_now,
                            collision_checker=collision_checker,
                            candidate_qs=[target_ik_q, pose_anchor_q],
                        )
                        print(
                            f"pose_anchor_{refine_stage_name} "
                            f"target_ik_pos_err={pose_anchor_debug['best_pos_err']:.4f} "
                            f"target_ik_ori_err={pose_anchor_debug['best_ori_err_deg']:.2f}deg "
                            f"collision_free={pose_anchor_debug['collision_free']} "
                            f"pipeline={pose_anchor_debug['pipeline']}"
                        )
                        pose_anchor_refine_level = desired_pose_anchor_refine_level
                        solver.set_target_joint(pose_anchor_q)
                        solver.reset_nominal()
                        solver.prime_nominal_towards_joint(q_now, pose_anchor_q)
                        cached_q_target = None
                        cached_mppi_debug = {"best_cost": np.nan, "cost_profile": "pose_alignment"}
                        command_q_target_prev = None
                solver.controller.num_samples = int(config.pose_samples)
                solver.controller.num_iterations = int(config.pose_iterations)
                solver.controller.delta_q_limit[:] = float(config.pose_delta_q_limit)
                solver.controller.noise_sigma[:] = float(config.pose_noise_sigma)
                solver.set_cost_evaluator(pose_alignment_cost)
                solver.set_target_transform(hover_target_transform)
                solver.set_target_joint(pose_anchor_q)
                if cached_q_target is None or step - last_replan_step >= max(config.pose_replan_stride, 1):
                    q_target, mppi_debug = solver.plan_next_joint_target(q_now)
                    q_target = q_now + float(config.q_blend) * (q_target - q_now)
                    q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                    cached_q_target = q_target.copy()
                    cached_mppi_debug = dict(mppi_debug)
                    last_replan_step = step
                    control_mode = "pose_mppi|replan"
                else:
                    q_target = cached_q_target.copy()
                    mppi_debug = dict(cached_mppi_debug)
                    mppi_debug["cost_profile"] = f"{mppi_debug['cost_profile']}_cached"
                    control_mode = "pose_mppi|cached"
                phase_name = "pose_align_high"
                target_filter = float(config.pose_target_filter)
                dq_schedule_metric = hover_pos_err_now
                q_error_gain = float(config.pose_q_error_dq_gain)
                dq_max_far = float(config.pose_dq_max_far)
                dq_max_near = float(config.pose_dq_max_near)
                dq_pt1_tau = float(config.pose_dq_pt1_tau)
                dq_acc_limit = float(config.pose_dq_acc_limit)
                dq_far_threshold = float(config.far_pos_threshold)
                dq_near_threshold = float(config.near_pos_threshold)
                log_target_transform = hover_target_transform.copy()
                task_target_pos = hover_target_pos
                task_target_rot6d = hover_target_rot6d
            elif stage == "vertical_descent":
                if len(descent_waypoint_transforms) <= 0:
                    raise RuntimeError("vertical descent stage is missing precomputed pose waypoints.")
                solver.controller.num_samples = int(config.descent_samples)
                solver.controller.num_iterations = int(config.descent_iterations)
                solver.controller.delta_q_limit[:] = float(config.descent_delta_q_limit)
                solver.controller.noise_sigma[:] = float(config.descent_noise_sigma)
                if active_mode != "vertical_descent":
                    solver.set_cost_evaluator(vertical_descent_cost)
                    if descent_nominal_seed_delta is not None:
                        solver.prime_nominal_from_action_bias(descent_nominal_seed_delta, tail_scale=0.82)
                    else:
                        solver.reset_nominal()
                    active_mode = "vertical_descent"
                    cached_q_target = None
                    command_q_target_prev = None
                log_target_transform = descent_waypoint_transforms[
                    min(max(descent_waypoint_index, 0), len(descent_waypoint_transforms) - 1)
                ].copy()
                solver.set_cost_evaluator(vertical_descent_cost)
                solver.set_target_transform(log_target_transform)
                solver.set_target_joint(None)
                phase_name = "vertical_descent"
                progress_ratio = (
                    1.0
                    if len(descent_waypoint_transforms) <= 0
                    else float(descent_waypoint_index) / float(len(descent_waypoint_transforms))
                )
                control_mode = f"vertical_pose_path[{100.0 * progress_ratio:05.1f}%]"
                target_filter = float(config.descent_target_filter)
                dq_schedule_metric = descent_pos_err_now
                q_error_gain = float(config.descent_q_error_dq_gain)
                dq_max_far = float(config.descent_dq_max_far)
                dq_max_near = float(config.descent_dq_max_near)
                dq_pt1_tau = float(config.descent_dq_pt1_tau)
                dq_acc_limit = float(config.descent_dq_acc_limit)
                dq_far_threshold = float(config.far_pos_threshold)
                dq_near_threshold = float(config.near_pos_threshold)
                task_target_pos = descent_target_pos
                task_target_rot6d = descent_target_rot6d
                should_replan = cached_q_target is None or step - last_replan_step >= 1
                if should_replan:
                    if cached_q_target is not None:
                        solver.prime_nominal_from_action_bias(cached_q_target - q_now, tail_scale=0.82)
                    elif descent_nominal_seed_delta is not None:
                        solver.prime_nominal_from_action_bias(descent_nominal_seed_delta, tail_scale=0.82)
                    q_target, mppi_debug = solver.plan_next_joint_target(q_now)
                    q_target = q_now + float(config.q_blend) * (q_target - q_now)
                    q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                    cached_q_target = q_target.copy()
                    cached_mppi_debug = dict(mppi_debug)
                    last_replan_step = step
                    control_mode = f"{control_mode}|replan"
                else:
                    q_target = cached_q_target.copy()
                    q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                    cached_q_target = q_target.copy()
                    mppi_debug = dict(cached_mppi_debug)
                    mppi_debug["cost_profile"] = f"{mppi_debug['cost_profile']}_cached"
                    control_mode = f"{control_mode}|cached"
            elif stage == "gripper_close":
                q_target = gripper_close_hold_q.copy()
                target_dq = np.zeros(7, dtype=np.float64)
                mppi_debug = {
                    "best_cost": np.nan,
                    "cost_profile": "gripper_close",
                    "collision_safety_cost": 0.0,
                }
                phase_name = "gripper_close"
                control_mode = f"close_gripper[{max(gripper_close_steps_remaining, 0):02d}]"
                log_target_transform = descent_target_transform.copy()
                task_target_pos = descent_target_pos
                task_target_rot6d = descent_target_rot6d
            elif stage == "vertical_lift":
                if len(lift_waypoint_transforms) <= 0 or lift_target_transform is None:
                    raise RuntimeError("vertical lift stage is missing precomputed pose waypoints.")
                solver.controller.num_samples = int(config.lift_samples)
                solver.controller.num_iterations = int(config.lift_iterations)
                solver.controller.delta_q_limit[:] = float(config.lift_delta_q_limit)
                solver.controller.noise_sigma[:] = float(config.lift_noise_sigma)
                if active_mode != "vertical_lift":
                    solver.set_cost_evaluator(vertical_lift_cost)
                    if lift_nominal_seed_delta is not None:
                        solver.prime_nominal_from_action_bias(lift_nominal_seed_delta, tail_scale=0.82)
                    else:
                        solver.reset_nominal()
                    active_mode = "vertical_lift"
                    cached_q_target = None
                    command_q_target_prev = None
                log_target_transform = lift_waypoint_transforms[
                    min(max(lift_waypoint_index, 0), len(lift_waypoint_transforms) - 1)
                ].copy()
                solver.set_cost_evaluator(vertical_lift_cost)
                solver.set_target_transform(log_target_transform)
                solver.set_target_joint(None)
                phase_name = "vertical_lift"
                progress_ratio = (
                    1.0
                    if len(lift_waypoint_transforms) <= 0
                    else float(lift_waypoint_index) / float(len(lift_waypoint_transforms))
                )
                control_mode = f"vertical_lift_path[{100.0 * progress_ratio:05.1f}%]"
                target_filter = float(config.lift_target_filter)
                dq_schedule_metric = lift_pos_err_now
                q_error_gain = float(config.lift_q_error_dq_gain)
                dq_max_far = float(config.lift_dq_max_far)
                dq_max_near = float(config.lift_dq_max_near)
                dq_pt1_tau = float(config.lift_dq_pt1_tau)
                dq_acc_limit = float(config.lift_dq_acc_limit)
                dq_far_threshold = float(config.far_pos_threshold)
                dq_near_threshold = float(config.near_pos_threshold)
                task_target_pos = lift_target_pos
                task_target_rot6d = lift_target_rot6d
                should_replan = cached_q_target is None or step - last_replan_step >= 1
                if should_replan:
                    if cached_q_target is not None:
                        solver.prime_nominal_from_action_bias(cached_q_target - q_now, tail_scale=0.82)
                    elif lift_nominal_seed_delta is not None:
                        solver.prime_nominal_from_action_bias(lift_nominal_seed_delta, tail_scale=0.82)
                    q_target, mppi_debug = solver.plan_next_joint_target(q_now)
                    q_target = q_now + float(config.q_blend) * (q_target - q_now)
                    q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                    cached_q_target = q_target.copy()
                    cached_mppi_debug = dict(mppi_debug)
                    last_replan_step = step
                    control_mode = f"{control_mode}|replan"
                else:
                    q_target = cached_q_target.copy()
                    q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                    cached_q_target = q_target.copy()
                    mppi_debug = dict(cached_mppi_debug)
                    mppi_debug["cost_profile"] = f"{mppi_debug['cost_profile']}_cached"
                    control_mode = f"{control_mode}|cached"
            else:
                raise RuntimeError(f"Unsupported stage: {stage}")

            if target_filter is not None:
                if command_q_target_prev is None:
                    command_q_target_prev = q_target.copy()
                else:
                    q_target = (
                        target_filter * q_target
                        + (1.0 - target_filter) * command_q_target_prev
                    )
                    q_target = np.clip(q_target, solver.q_mins, solver.q_maxs)
                    command_q_target_prev = q_target.copy()
                target_dq = compute_target_dq_schedule(
                    pos_err_now=dq_schedule_metric,
                    q_now=q_now,
                    dq_now=dq_now,
                    q_target=q_target,
                    command_dt=config.command_dt,
                    far_pos_threshold=dq_far_threshold,
                    near_pos_threshold=dq_near_threshold,
                    q_error_gain=q_error_gain,
                    dq_max_far=dq_max_far,
                    dq_max_near=dq_max_near,
                    dq_pt1_tau=dq_pt1_tau,
                    dq_acc_limit=dq_acc_limit,
                )
            if stage == "vertical_descent":
                descent_nominal_seed_delta = (q_target - q_now).astype(np.float32)
            elif stage == "vertical_lift":
                lift_nominal_seed_delta = (q_target - q_now).astype(np.float32)

            runtime.monitor_target_transform = log_target_transform.copy()
            if stage in {"gripper_open", "pose_align_high", "vertical_descent"}:
                gripper.open_with_force(config.gripper_open_force, config.command_dt)
            elif stage in {"gripper_close", "vertical_lift"}:
                gripper.close_with_force(config.gripper_close_force, config.command_dt)

            inner_debug = _execute_inner_loop_segment(
                config=config,
                runtime=runtime,
                q_now=q_now,
                dq_now=dq_now,
                q_target=q_target,
                target_dq=target_dq,
                phase_name=phase_name,
                step=step,
                render_callback=render_callback,
            )

            q_solution = inner_debug["q_after"].astype(np.float32)
            _, _, task_pos_err, task_ori_err = _log_outer_step(
                run_logger=run_logger,
                solver=solver,
                step=step,
                phase_name=phase_name,
                control_mode=control_mode,
                q_target=q_target,
                target_dq=target_dq,
                inner_debug=inner_debug,
                mppi_debug=mppi_debug,
                log_target_transform=log_target_transform,
                task_target_pos=task_target_pos,
                task_target_rot6d=task_target_rot6d,
            )

            history.append(
                {
                    "step": step,
                    "phase": phase_name,
                    "q": q_solution.copy(),
                    "torque": inner_debug["torque"].copy(),
                    "final_pos_err": task_pos_err,
                    "final_ori_err_deg": float(np.degrees(task_ori_err)),
                    "best_cost": mppi_debug["best_cost"],
                }
            )

            relevant_contacts = get_relevant_contacts(solver.model, solver.data)
            if relevant_contacts and (config.log_contacts or config.stop_on_contact):
                for pair, dist in relevant_contacts:
                    print(f"contact step={step:03d} pair={pair} dist={dist:.6f}")
                if config.stop_on_contact:
                    print("Stopping early because a relevant contact was detected.")
                    break

            print(
                f"step={step:03d} phase={phase_name} mode={control_mode} "
                f"phase_pos_err={task_pos_err:.4f} "
                f"phase_ori_err={np.degrees(task_ori_err):.2f}deg "
                f"best_cost={mppi_debug['best_cost']:.3f} profile={mppi_debug['cost_profile']} "
                f"torque={inner_debug['torque']}"
            )

            if task_pos_err + 0.2 * task_ori_err < best_pos_err + 0.2 * best_ori_err:
                best_q = q_solution.copy()
                best_pos_err = task_pos_err
                best_ori_err = task_ori_err

            if stage == "gripper_open":
                gripper_open_steps_remaining = max(gripper_open_steps_remaining - 1, 0)
            elif stage == "gripper_close":
                gripper_close_steps_remaining = max(gripper_close_steps_remaining - 1, 0)

        debug = {
            "best_pos_err": float(best_pos_err),
            "best_ori_err_deg": float(np.degrees(best_ori_err)),
            "history": history,
        }

        print("hover_target_transform=")
        print(hover_target_transform)
        print("descent_target_transform=")
        print(descent_target_transform)
        print("q_solution=", best_q)
        print(f"best_pos_err={debug['best_pos_err']:.6f} m")
        print(f"best_ori_err_deg={debug['best_ori_err_deg']:.3f} deg")

        if visual_runtime.video_recorder is not None:
            visual_runtime.video_recorder.capture(force=True)

        if viewer is not None:
            inner_loop.clear_torque()
            while viewer.is_alive:
                viewer.render()
                time.sleep(0.02)
            viewer.close()
    finally:
        _finalize_runtime(runtime, visual_runtime)


if __name__ == "__main__":
    main()

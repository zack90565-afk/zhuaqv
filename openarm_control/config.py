from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from openarm_control.grasp.types import MotionLimits


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENE_PATH = PROJECT_ROOT / "scenes" / "generated" / "openarm_tabletop_mug_scene_tcp_targets.xml"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "third_party" / "PINN_OpenArm_waihuan" / "openarm_pinn_model"
DEFAULT_TRAJECTORY_DIR = PROJECT_ROOT / "trajectory_recordings"

# 默认抓取场景包和位姿文件参数。命令行可以覆盖路径，但默认值只在这里维护。
DEFAULT_SCENE_DIR = PROJECT_ROOT / "scenes" / "bundles" / "mug_physical_grasp"
DEFAULT_BASE_SCENE = DEFAULT_SCENE_DIR / "openarm_tabletop_mug_scene.xml"
DEFAULT_PREGRASP_OFFSET_M = 0.08
DEFAULT_TCP_POSE_INDEX = 0

# 目标 body 名称。生成场景和执行状态机使用同一套名称，避免脚本里重复写死。
TCP_CONTROL_TARGET_BODY_NAME = "tcp_control_target_pose"
PREGRASP_CONTROL_TARGET_BODY_NAME = "pregrasp_control_target_pose"
VISUAL_TCP_TARGET_BODY_NAME = "tcp_target_pose"
VISUAL_PREGRASP_TARGET_BODY_NAME = "pregrasp_target_pose"

# M2T2 / best_tcp_pose 到 OpenArm 控制 TCP 的坐标轴映射。
DEFAULT_TCP_AXIS_MAPPING = (
    (-1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class PoseSolverTuning:
    """MPPI 位姿求解器内部调参。

    这些参数控制目标关节引导、近距离 MPPI 缩放和平台期检测。以前写在
    pose_solver.py 里，现在统一放到 config，避免实际执行时出现隐藏阈值。
    """

    default_delta_q_limit: tuple[float, float, float, float, float, float, float] = (0.070,) * 7
    default_noise_sigma: tuple[float, float, float, float, float, float, float] = (0.024,) * 7

    near_pos_threshold_m: float = 0.08
    near_ori_threshold_deg: float = 12.0
    near_delta_q_scale: float = 0.50
    near_noise_sigma_scale: float = 0.45
    near_temperature_scale: float = 0.65
    near_max_samples: int = 32
    near_max_iterations: int = 2

    mid_pos_threshold_m: float = 0.16
    mid_ori_threshold_deg: float = 22.0
    mid_delta_q_scale: float = 0.70
    mid_noise_sigma_scale: float = 0.65
    mid_temperature_scale: float = 0.78
    mid_max_samples: int = 64
    mid_max_iterations: int = 3

    far_field_joint_err_threshold_rad: float = 0.25
    far_field_pos_threshold_m: float = 0.08
    far_field_ori_threshold_deg: float = 10.0
    plateau_pos_progress_threshold_m: float = 0.0015
    plateau_ori_progress_threshold_deg: float = 0.30
    plateau_joint_progress_threshold_rad: float = 0.008
    plateau_required_count: int = 8

    target_refine_num_steps: int = 140
    target_refine_position_weights: tuple[float, float, float] = (1.0, 1.0, 1.6)
    target_refine_orientation_weight: float = 1.8
    target_refine_damping: float = 0.05
    target_refine_max_delta_q: float = 0.035

    local_pose_num_steps: int = 100
    local_pose_position_weights: tuple[float, float, float] = (1.8, 1.8, 2.6)
    local_pose_orientation_weight: float = 1.0
    local_pose_damping: float = 0.03
    local_pose_max_delta_q: float = 0.02
    local_pose_collision_weight: float = 1.0

    model_pose_num_steps: int = 100
    model_pose_position_weights: tuple[float, float, float] = (1.8, 1.8, 2.6)
    model_pose_orientation_weight: float = 0.4
    model_pose_damping: float = 0.03
    model_pose_max_delta_q: float = 0.025
    model_pose_pos_tolerance_m: float = 0.01
    model_pose_ori_tolerance_deg: float = 15.0


@dataclass(frozen=True)
class RolloutCostTuning:
    """MPPI rollout 代价函数参数。

    这里控制 MPPI 如何权衡位姿跟踪、目标关节引导、动作平滑和碰撞安全。
    build_pose_alignment_cost_evaluator 会从这里读取，不再在 rollout_cost.py 中写死。
    """

    pregrasp_position_running_weight: float = 320.0
    pregrasp_position_terminal_weight: float = 2600.0
    pregrasp_position_axis_weights: tuple[float, float, float] = (1.8, 1.8, 2.4)
    pregrasp_orientation_running_weight: float = 95.0
    pregrasp_orientation_terminal_weight: float = 1050.0
    pregrasp_joint_anchor_running_weight: float = 36.0
    pregrasp_joint_anchor_terminal_weight: float = 240.0
    pregrasp_action_weight: float = 0.0045
    pregrasp_smooth_weight: float = 0.0025
    pregrasp_box_weight_scale: float = 0.20
    pregrasp_box_hard_weight_scale: float = 7.5
    pregrasp_box_hard_clearance_ratio: float = 0.28
    pregrasp_self_collision_weight: float = 76.8
    pregrasp_static_collision_weight: float = 62.4
    pregrasp_self_extra_clearance_m: float = 0.020
    pregrasp_static_extra_clearance_m: float = 0.025
    pregrasp_self_hard_weight_scale: float = 7.5
    pregrasp_static_hard_weight_scale: float = 7.5
    pregrasp_self_hard_clearance_ratio: float = 0.28
    pregrasp_static_hard_clearance_ratio: float = 0.28
    pregrasp_singularity_weight: float = 80.0
    pregrasp_singularity_threshold: float = 0.18
    pregrasp_singularity_joint_indices: tuple[int, ...] = (3, 5)
    pregrasp_joint_limit_weight: float = 90.0
    pregrasp_joint_limit_margin_ratio: float = 0.12

    descent_position_running_weight: float = 420.0
    descent_position_terminal_weight: float = 3600.0
    descent_position_axis_weights: tuple[float, float, float] = (1.4, 1.4, 1.8)
    descent_orientation_running_weight: float = 44.0
    descent_orientation_terminal_weight: float = 460.0
    descent_joint_anchor_running_weight: float = 0.0
    descent_joint_anchor_terminal_weight: float = 0.0
    descent_action_weight: float = 0.0015
    descent_smooth_weight: float = 0.0035
    descent_box_weight_scale: float = 0.10
    descent_box_hard_weight_scale: float = 5.5
    descent_box_hard_clearance_ratio: float = 0.24
    descent_self_collision_weight: float = 32.0
    descent_static_collision_weight: float = 36.4
    descent_self_extra_clearance_m: float = 0.020
    descent_static_extra_clearance_m: float = 0.025
    descent_self_hard_weight_scale: float = 5.5
    descent_static_hard_weight_scale: float = 5.5
    descent_self_hard_clearance_ratio: float = 0.24
    descent_static_hard_clearance_ratio: float = 0.24
    descent_singularity_weight: float = 120.0
    descent_singularity_threshold: float = 0.20
    descent_singularity_joint_indices: tuple[int, ...] = (3, 5)
    descent_joint_limit_weight: float = 0.0
    descent_joint_limit_margin_ratio: float = 0.14


@dataclass(frozen=True)
class CollisionTuning:
    """碰撞近似和路径安全参数。

    这些值会影响碰撞球半径、桌面/平台安全间隙、路径离散检查密度和碰撞代价权重。
    """

    body_radius_scale: float = 0.42
    min_body_radius: float = 0.025
    max_body_radius: float = 0.09
    scene_object_min_radius: float = 0.02
    scene_object_max_radius: float = 0.12
    tcp_box_radius_scale: float = 0.55
    static_body_link0_radius: float = 0.09
    static_body_default_radius: float = 0.07

    platform_clearance_m: float = 0.08
    platform_weight: float = 220.0
    table_clearance_m: float = 0.025
    table_weight: float = 360.0

    static_extra_clearance_m: float = 0.025
    self_extra_clearance_m: float = 0.020
    self_collision_weight: float = 320.0
    static_collision_weight: float = 260.0
    collision_validity_tolerance: float = 0.5
    out_of_bounds_penalty: float = 1e6

    guided_path_edge_step_rad: float = 0.025
    soft_collision_validity_tolerance: float = 0.75
    guided_path_allowed_penalty_rise: float = 0.20
    collision_recovery_allowed_penalty_rise: float = 0.03
    guided_path_numeric_tolerance: float = 0.02
    guided_path_step_scales: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125)
    guided_path_mean_weight: float = 0.35
    guided_path_excess_weight: float = 16.0


DEFAULT_ROLLOUT_COST_TUNING = RolloutCostTuning()
DEFAULT_COLLISION_TUNING = CollisionTuning()


@dataclass(frozen=True)
class PickPlaceTaskConfig:
    """One object-level pick-and-place target for a continuous multi-object run."""

    object_body_name: str
    scene_dir: Path
    tcp_pose_path: Path
    place_body_pose_path: Path
    place_body_position: tuple[float, float, float]
    pregrasp_offset_m: float
    tcp_control_pose: object
    pregrasp_control_pose: object
    tcp_pose_in_object: object
    pregrasp_pose_in_object: object
    place_body_pose: object | None = None
    place_tcp_control_pose: object | None = None
    preplace_tcp_control_pose: object | None = None
    grasp_width_m: float | None = None
    base_pick_anchor_xyz: tuple[float, float, float] | None = None
    base_place_anchor_xyz: tuple[float, float, float] | None = None
    label: str = ""


@dataclass(frozen=True)
class PregraspMPPIConfig:
    # 场景和模型路径。命令行只改路径，不改下面的控制参数。
    scene_path: Path = DEFAULT_SCENE_PATH
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR
    predictor_mode: str = "pinn"

    # MuJoCo body 名称：预抓取目标、最终抓取目标和机器人 TCP
    target_body_name: str = "pregrasp_target_pose"
    descent_target_body_name: str = "tcp_target_pose"
    descent_target_local_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tcp_body_name: str = "openarm_left_hand_tcp"
    dynamic_grasp_reference_body_name: str | None = None
    dynamic_tcp_pose_in_object: object = None
    dynamic_pregrasp_pose_in_object: object = None
    dynamic_target_position_alpha: float = 0.25
    dynamic_target_orientation_alpha: float = 0.20
    dynamic_target_max_position_step_m: float = 0.010
    dynamic_target_descent_position_alpha: float = 0.85
    dynamic_target_descent_orientation_alpha: float = 0.65

    # 运动约束。max_joint_step_rad 会展开成 MPPI 每个关节单步 delta-q 上限。
    motion_limits: MotionLimits = field(
        default_factory=lambda: MotionLimits(
            max_tcp_speed_mps=0.06,
            max_tcp_accel_mps2=0.20,
            max_tcp_angular_speed_radps=0.50,
            max_tcp_angular_accel_radps2=2.0,
            max_joint_step_rad=0.070,
        )
    )

    # 状态机最大步数。所有阶段超时都从这里改，不在脚本里二次覆盖。
    max_steps: int = 200
    gripper_open_max_steps: int = 520
    descent_max_steps: int = 500
    gripper_close_max_steps: int = 420
    hold_steps: int = 1

    # MPPI 主控制参数。mujoco/pinn 两种 predictor 的差异通过下面两组参数选择。
    command_dt: float = 0.5
    pregrasp_command_dt: float = 0.5
    horizon: int = 14
    mujoco_horizon: int = 8
    samples: int = 128
    mujoco_samples: int = 32
    iterations: int = 4
    mujoco_iterations: int = 1
    temperature: float = 0.75
    delta_q_limit: tuple[float, float, float, float, float, float, float] | None = None
    noise_sigma: tuple[float, float, float, float, float, float, float] = (0.024,) * 7
    pregrasp_mppi_delta_q_limit: tuple[float, float, float, float, float, float, float] | None = (0.085,) * 7
    pregrasp_mppi_noise_sigma: tuple[float, float, float, float, float, float, float] | None = (0.020,) * 7
    pregrasp_mppi_temperature: float | None = 0.72
    pregrasp_mppi_samples: int | None = None
    pregrasp_mppi_iterations: int | None = None
    command_filter_enabled: bool = True
    default_command_filter_alpha: float = 0.60
    default_command_filter_max_delta_q: float = 0.050
    pregrasp_command_filter_alpha: float = 0.72
    pregrasp_command_filter_max_delta_q: float = 0.070
    descent_command_filter_alpha: float = 0.58
    descent_command_filter_max_delta_q: float = 0.034
    lift_command_filter_alpha: float = 0.62
    lift_command_filter_max_delta_q: float = 0.045
    preplace_command_filter_alpha: float = 0.62
    preplace_command_filter_max_delta_q: float = 0.040
    place_descent_command_filter_alpha: float = 0.42
    place_descent_command_filter_max_delta_q: float = 0.025
    pos_tolerance: float = 0.055
    ori_tolerance_deg: float = 10.0
    pose_solver_tuning: PoseSolverTuning = field(default_factory=PoseSolverTuning)
    rollout_cost_tuning: RolloutCostTuning = field(default_factory=RolloutCostTuning)
    collision_tuning: CollisionTuning = field(default_factory=CollisionTuning)

    # 从预抓取位姿直线接近最终抓取位姿。
    descent_pos_tolerance: float = 0.015
    descent_ori_tolerance_deg: float = 4.0
    descent_grasp_ready_pos_tolerance: float = 0.020
    descent_grasp_ready_ori_tolerance_deg: float = 8.0
    descent_grasp_ready_geometry_enabled: bool = True
    descent_grasp_ready_geometry_min_lateral_tolerance_m: float = 0.025
    descent_grasp_ready_geometry_max_lateral_tolerance_m: float = 0.045
    descent_grasp_ready_geometry_lateral_margin_m: float = 0.015
    descent_grasp_ready_geometry_plane_tolerance_m: float = 0.065
    descent_grasp_ready_geometry_ori_tolerance_deg: float = 35.0
    descent_delta_q_limit_scale: float = 0.50
    descent_noise_sigma_scale: float = 0.35
    descent_temperature: float = 0.55
    descent_mppi_delta_q_limit: tuple[float, float, float, float, float, float, float] | None = (0.035,) * 7
    descent_mppi_noise_sigma: tuple[float, float, float, float, float, float, float] | None = (0.008,) * 7
    descent_mppi_temperature: float | None = 0.45
    descent_mppi_samples: int | None = 96
    descent_mppi_iterations: int | None = 4
    descent_samples: int = 128
    mujoco_descent_samples: int = 40
    descent_iterations: int = 5
    mujoco_descent_iterations: int = 1
    descent_cartesian_step_m: float = 0.010

    # TCP 路标参数。当前使用直连插值模式：不做抬高/后退候选搜索，不做 IK 路径验证。
    plan_tcp_waypoints: bool = True
    tcp_waypoint_spacing_m: float = 0.065
    tcp_path_direct_interpolation_only: bool = False
    tcp_path_validation_waypoint_stride: int = 3
    tcp_waypoint_reach_tolerance_m: float = 0.08
    tcp_waypoint_ori_tolerance_deg: float = 10.0
    tcp_waypoint_advance_tolerance_m: float = 0.050
    tcp_waypoint_advance_ori_tolerance_deg: float = 18.0
    tcp_waypoint_final_advance_tolerance_m: float = 0.030
    tcp_waypoint_final_advance_ori_tolerance_deg: float = 8.0
    tcp_waypoint_lookahead_count: int = 3
    tcp_waypoint_skip_if_final_near_m: float = 0.090
    tcp_waypoint_skip_if_final_near_ori_deg: float = 10.0
    tcp_path_orientation_progress_exponent: float = 0.45
    tcp_path_lift_clearance_m: float = 0.06
    # clearance_lift 不再手工指定倾斜角。路径规划会组合这些候选抬升高度和远离目标距离，
    # 再通过 IK、碰撞验证和路径打分自动选择实际倾斜程度。
    tcp_path_lift_clearance_scales: tuple[float, ...] = (1.5, 2.0, 2.5)
    tcp_path_lift_away_scales: tuple[float, ...] = (0.75, 1.0)
    tcp_path_lift_away_max_m: float = 0.16
    tcp_path_rrt_like_trials: int = 10
    tcp_path_rrt_like_side_shift_scale: float = 0.65
    tcp_path_obstacle_influence_radius_m: float = 0.22
    tcp_path_obstacle_avoidance_shift_m: float = 0.12
    tcp_path_obstacle_lift_scale: float = 1.0
    tcp_path_include_direct_candidate: bool = True
    tcp_path_include_rrt_like_candidates: bool = True
    tcp_path_allow_soft_collision_candidates: bool = True
    tcp_path_validation_ik_steps: int = 32
    # 路径验证自适应参数。验证 IK 会根据相邻检查点的笛卡尔距离增加迭代步数；
    # waypoint 位置容差会随 waypoint 间距放宽，但被 max_pos_tolerance 限制，避免过松。
    tcp_path_validation_ik_steps_per_waypoint: int = 4
    tcp_path_validation_max_ik_steps: int = 64
    tcp_path_validation_pos_tolerance_spacing_scale: float = 2.0
    tcp_path_validation_max_pos_tolerance_m: float = 0.10
    tcp_path_validation_model_damping: float = 0.2
    tcp_path_validation_local_damping: float = 0.03
    tcp_path_validation_collision_weight: float = 0.9
    tcp_path_validation_min_pos_tolerance_m: float = 0.025
    tcp_path_validation_min_ori_tolerance_deg: float = 18.0
    tcp_path_length_score_weight: float = 0.008
    tcp_path_length_score_unit_m: float = 0.01
    tcp_path_max_penalty_weight: float = 3.0
    tcp_path_mean_penalty_weight: float = 1.4
    tcp_path_clearance_reward_weight: float = 0.65
    tcp_path_soft_clearance_target_m: float = 0.035
    tcp_path_soft_clearance_shortfall_weight: float = 2.2
    tcp_path_soft_clearance_reward_weight: float = 0.9
    # TCP 路径规划诊断输出。用于查看候选 waypoint 路径是否生成、IK 验证为何失败。
    path_planning_debug_print: bool = True

    # 夹爪开闭判据
    gripper_open_aperture_tol: float = 0.002
    gripper_open_velocity_tol: float = 0.010
    gripper_grasp_width_open_margin_m: float = 0.030
    gripper_close_aperture_step: float = 0.004
    gripper_close_aperture_tol: float = 0.004
    gripper_close_velocity_tol: float = 0.010
    gripper_contact_min_steps: int = 32
    gripper_min_aperture_target_epsilon: float = 1e-6

    # 预抓取 TCP 路标跟踪参数。开启后，预抓取阶段也会先规划 TCP waypoint，
    # 再逐点交给 MPPI/局部 IK 跟踪；关闭或规划失败时退回直接追踪预抓取目标。
    pregrasp_plan_tcp_waypoints: bool = True
    pregrasp_position_weights: tuple[float, float, float] = (6.0, 6.0, 8.0)
    pregrasp_orientation_weight: float = 2.0
    pregrasp_max_delta_q: float = 0.045
    pregrasp_collision_weight: float = 1.0
    pregrasp_allow_local_refine_with_waypoints: bool = False
    # 预抓取阶段诊断输出。pregrasp_debug_every=1 表示每个外层控制周期都打印一次。
    pregrasp_debug_print: bool = True
    pregrasp_debug_every: int = 1

    # 预抓取近距离局部精修参数。
    pregrasp_local_refine_pos_threshold_m: float = 0.035
    pregrasp_local_refine_ori_threshold_deg: float = 8.0
    pregrasp_local_refine_model_steps: int = 100
    pregrasp_local_refine_local_steps: int = 220
    pregrasp_local_refine_position_weights: tuple[float, float, float] = (3.2, 3.2, 4.4)
    pregrasp_local_refine_orientation_weight: float = 2.0
    pregrasp_local_refine_damping: float = 0.03
    pregrasp_local_refine_max_delta_q: float = 0.028
    pregrasp_local_refine_collision_weight: float = 1.0
    local_refine_min_joint_delta_norm: float = 1e-4

    # 预抓取平台期接受条件。严格阈值不到位但误差稳定时，允许进入开爪阶段。
    pregrasp_plateau_stable_delta_m: float = 0.0015
    pregrasp_plateau_min_pos_limit_m: float = 0.090
    pregrasp_plateau_min_lateral_limit_m: float = 0.010
    pregrasp_plateau_min_vertical_limit_m: float = 0.020

    # 下降到抓取位姿阶段的局部 IK / MPPI 参数。
    descent_position_weights: tuple[float, float, float] = (12.0, 12.0, 12.0)
    descent_orientation_weight: float = 0.55
    descent_max_delta_q: float = 0.035
    descent_local_pos_threshold_m: float = 0.030
    descent_local_ori_threshold_deg: float = 12.0
    descent_collision_weight: float = 0.20
    descent_allow_local_refine_with_waypoints: bool = True

    # 通用笛卡尔局部精修参数，solve_cartesian_pose_step 会使用。
    cartesian_model_refine_steps: int = 120
    cartesian_model_refine_damping: float = 0.025
    cartesian_local_refine_steps: int = 220
    cartesian_local_refine_damping: float = 0.02

    # 抓取后抬升阶段。
    lift_after_grasp: bool = True
    lift_height_m: float = 0.11
    lift_max_steps: int = 280
    lift_cartesian_step_m: float = 0.003
    lift_pos_tolerance: float = 0.02
    lift_ori_tolerance_deg: float = 18.0
    lift_position_weights: tuple[float, float, float] = (10.0, 10.0, 6.5)
    lift_orientation_weight: float = 0.14
    lift_max_delta_q: float = 0.025
    lift_mppi_delta_q_limit: tuple[float, float, float, float, float, float, float] | None = (0.030,) * 7
    lift_mppi_noise_sigma: tuple[float, float, float, float, float, float, float] | None = (0.011,) * 7
    lift_mppi_temperature: float | None = 0.55
    lift_mppi_samples: int | None = 96
    lift_mppi_iterations: int | None = 3
    lift_local_pos_threshold_m: float = 0.06
    lift_local_ori_threshold_deg: float = 16.0
    lift_collision_weight: float = 0.35
    lift_allow_local_refine_with_waypoints: bool = False

    # 演示用近似附着。纯物理抓取应保持为 None。
    attach_body_after_grasp_name: str | None = None

    # Simulated whole-robot base motion between pick and place areas.
    base_shift_after_grasp_enabled: bool = True
    base_shift_after_grasp_xyz: tuple[float, float, float] = (-0.08, 0.0, 0.0)
    base_shift_after_place_enabled: bool = True
    base_shift_after_place_xyz: tuple[float, float, float] = (0.08, 0.0, 0.0)
    base_shift_duration_s: float = 2.0

    # 抬升后的放置流程。
    place_after_lift: bool = True
    place_object_body_name: str | None = None
    # 放置目标模式：
    # - grasp_tcp_local_offset：以抓取 TCP 位姿为基准，沿其局部坐标系平移生成固定放置 TCP 位姿。
    # - place_xy_candidates：使用下面的 world xy 候选点选择逻辑。
    place_target_mode: str = "grasp_tcp_local_offset"
    place_tcp_local_offset_from_grasp: tuple[float, float, float] = (0.0, 0.05, 0.0)
    place_body_position: tuple[float, float, float] | None = None
    place_xy: tuple[float, float] = (0.45, 0.20)
    place_xy_candidate_offsets: tuple[tuple[float, float], ...] = (
        (0.00, 0.00),
        (-0.08, -0.04),
        (-0.12, -0.07),
        (-0.15, -0.10),
        (-0.10, -0.10),
        (-0.05, -0.12),
        (0.00, -0.12),
        (-0.10, 0.00),
        (-0.05, -0.04),
        (-0.15, -0.07),
    )
    place_orientation_mode: str = "held"
    place_preheight_m: float = 0.10
    place_release_clearance_m: float = 0.006
    place_max_steps: int = 420
    place_descent_max_steps: int = 420
    gripper_release_max_steps: int = 220
    post_release_close_max_steps: int = 220
    post_release_lift_height_m: float = 0.07
    post_release_lift_max_steps: int = 260
    place_pos_tolerance: float = 0.025
    place_ori_tolerance_deg: float = 15.0
    place_cartesian_step_m: float = 0.004
    gripper_release_aperture_step: float = 0.003

    # 放置候选点选择评分和可行性阈值。
    place_candidate_min_pos_tolerance_m: float = 0.04
    place_candidate_pos_tolerance_scale: float = 1.8
    place_candidate_min_ori_tolerance_deg: float = 8.0
    place_candidate_ori_tolerance_scale: float = 1.2
    place_candidate_infeasible_penalty: float = 100.0
    place_candidate_pos_weight: float = 8.0
    place_candidate_ori_weight: float = 0.03
    place_candidate_xy_weight: float = 0.8
    place_candidate_collision_weight: float = 0.05

    # 预放置和放置下降阶段。
    preplace_position_weights: tuple[float, float, float] = (6.0, 6.0, 5.0)
    preplace_orientation_weight: float = 0.80
    preplace_max_delta_q: float = 0.036
    preplace_mppi_delta_q_limit: tuple[float, float, float, float, float, float, float] | None = (0.045,) * 7
    preplace_mppi_noise_sigma: tuple[float, float, float, float, float, float, float] | None = (0.014,) * 7
    preplace_mppi_temperature: float | None = 0.60
    preplace_mppi_samples: int | None = 96
    preplace_mppi_iterations: int | None = 3
    preplace_local_pos_threshold_m: float = 0.12
    preplace_local_ori_threshold_deg: float = 22.0
    preplace_collision_weight: float = 0.20
    preplace_allow_local_refine_with_waypoints: bool = True

    place_descent_position_weights: tuple[float, float, float] = (5.0, 5.0, 5.0)
    place_descent_orientation_weight: float = 0.45
    place_descent_max_delta_q: float = 0.025
    place_descent_mppi_delta_q_limit: tuple[float, float, float, float, float, float, float] | None = (0.025,) * 7
    place_descent_mppi_noise_sigma: tuple[float, float, float, float, float, float, float] | None = (0.007,) * 7
    place_descent_mppi_temperature: float | None = 0.45
    place_descent_mppi_samples: int | None = 96
    place_descent_mppi_iterations: int | None = 3
    place_descent_local_pos_threshold_m: float = 0.07
    place_descent_local_ori_threshold_deg: float = 14.0
    place_descent_collision_weight: float = 0.25
    place_descent_allow_local_refine_with_waypoints: bool = True

    # 放置完成后的回位动作。home_q=None 时使用仿真加载后的左臂初始关节角。
    return_home_after_place: bool = True
    home_q: tuple[float, float, float, float, float, float, float] | None = None
    return_home_q2_lift_rad: float = -1.5707963267948966
    return_home_max_steps: int = 320
    return_home_joint_tolerance_rad: float = 0.025
    return_home_velocity_tolerance_radps: float = 0.08

    # 轨迹记录和回放设置
    record_trajectory: bool = True
    trajectory_dir: Path = DEFAULT_TRAJECTORY_DIR
    trajectory_path: Path | None = None
    playback_fps: float = 60.0
    headless: bool = True
    print_every: int = 50
    pick_place_tasks: tuple[PickPlaceTaskConfig, ...] = ()



DEFAULT_PREGRASP_MPPI_CONFIG = PregraspMPPIConfig()


def build_pregrasp_mppi_config(**overrides) -> PregraspMPPIConfig:
    return replace(DEFAULT_PREGRASP_MPPI_CONFIG, **overrides)

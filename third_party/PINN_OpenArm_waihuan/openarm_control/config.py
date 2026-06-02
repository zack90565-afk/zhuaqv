"""项目统一配置中心。

输入：
- 项目运行、训练、绘图、数据生成等模块需要的全部可调参数。

输出：
- 供各脚本和模块直接导入使用的配置对象与调参常量。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MUJOCO_ASSET_DIR = PROJECT_ROOT / "assets" / "mujoco"
DEFAULT_SCENE_PATH = MUJOCO_ASSET_DIR / "scene.xml"
DEFAULT_BIMANUAL_XML_PATH = MUJOCO_ASSET_DIR / "openarm_bimanual.xml"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "openarm_pinn_model"
DEFAULT_RESULT_DIR = PROJECT_ROOT / "result"
DEFAULT_PLOT_DIR = DEFAULT_RESULT_DIR / "plot"
DEFAULT_DYNAMICS_DATA_CSV = PROJECT_ROOT / "openarm_dynamics_four_modes.csv"
DEFAULT_KINEMATIC_DATA_CSV = PROJECT_ROOT / "openarm_left_5deg_10k_cleaned.csv"


@dataclass
class HoverRunnerConfig:
    """抓取任务主流程配置。

    说明：
    - 配置类名沿用历史命名，避免影响既有入口脚本。
    - 当前主流程采用“RRT 全局规划到上方抓取点 + MPPI 双模态局部规划”，
      不再走抓取 FSM。
    """

    scene: Path = DEFAULT_SCENE_PATH  # MuJoCo 场景 XML 路径。
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR  # PINN 检查点目录。
    predictor_backend: str = "trained"  # 位姿预测后端，可选 `trained` / `mujoco`。
    seed: int | None = 7  # 随机种子，设为 `None` 表示不固定随机性。
    top_grasp_height: float = 0.08  # 上方抓取点相对方块中心的高度偏置，单位米。
    steps: int = 900  # 外环最大步数。
    hold_steps: int = 8  # 达到目标后保持的额外步数。
    samples: int = 160  # 路径跟踪阶段 MPPI 采样数。
    iterations: int = 1  # 路径跟踪阶段 MPPI 迭代数。
    horizon: int = 9  # MPPI 控制时域长度。
    temperature: float = 1.1  # MPPI softmax 温度。
    delta_q_limit: float = 0.05  # 路径跟踪阶段单步关节增量限幅。
    noise_sigma: float = 0.02  # 路径跟踪阶段采样噪声标准差。
    pose_delta_q_limit: float = 0.055  # 姿态对齐阶段单步关节增量限幅。
    pose_noise_sigma: float = 0.018  # 姿态对齐阶段采样噪声标准差。
    q_blend: float = 1.0  # MPPI 关节目标与当前关节的混合比例。
    path_follow_weight: float = 0.90  # 全局路径参考和局部 MPPI 修正的融合权重。
    command_dt: float = 0.03  # 外环控制周期，单位秒。
    mppi_replan_stride: int = 2  # 路径跟踪阶段每隔多少步重规划一次。
    pose_replan_stride: int = 1  # 姿态对齐阶段每隔多少步重规划一次。
    pose_target_filter: float = 0.92  # 姿态对齐阶段目标关节低通滤波系数。
    pose_samples: int = 288  # 姿态对齐阶段 MPPI 采样数。
    pose_iterations: int = 2  # 姿态对齐阶段 MPPI 迭代数。
    pose_hold_pos_tol: float = 0.012  # 判定已到达上方抓取点的位置容差，单位米。
    pose_hold_ori_tol_deg: float = 5.0  # 判定已到达上方抓取点姿态的容差，单位度。
    descent_z_step: float = 0.008  # 垂直下降轨迹的 TCP 离散步长，单位米；在当前 0.08 m 下降高度下对应 10 个路径点。
    descent_samples: int = 384  # 垂直下降阶段 MPPI 采样数。
    descent_iterations: int = 2  # 垂直下降阶段 MPPI 迭代数。
    descent_delta_q_limit: float = 0.060  # 垂直下降阶段单步关节增量限幅。
    descent_noise_sigma: float = 0.024  # 垂直下降阶段采样噪声标准差。
    descent_target_filter: float = 0.60  # 垂直下降阶段目标关节低通滤波系数。
    descent_q_error_dq_gain: float = 1.38  # 垂直下降阶段关节误差速度增益。
    descent_dq_max_far: float = 1.00  # 垂直下降阶段远距离速度上限。
    descent_dq_max_near: float = 0.30  # 垂直下降阶段近距离速度上限。
    descent_dq_pt1_tau: float = 0.013  # 垂直下降阶段 PT1 时间常数。
    descent_dq_acc_limit: float = 16.0  # 垂直下降阶段速度变化率限幅。
    descent_hold_pos_tol: float = 0.020  # 判定已到达质心目标的位置容差，单位米。
    descent_hold_ori_tol_deg: float = 8.0  # 判定已到达质心目标姿态的容差，单位度。
    lift_delta_z: float = 0.08  # 抓取完成后，TCP 沿世界 z 轴垂直上抬的高度。
    lift_samples: int = 256  # 垂直抬升阶段 MPPI 采样数。
    lift_iterations: int = 1  # 垂直抬升阶段 MPPI 迭代数。
    lift_delta_q_limit: float = 0.085  # 垂直抬升阶段单步关节增量限幅。
    lift_noise_sigma: float = 0.030  # 垂直抬升阶段采样噪声标准差。
    lift_target_filter: float = 0.35  # 垂直抬升阶段目标关节低通滤波系数。
    lift_q_error_dq_gain: float = 1.85  # 垂直抬升阶段关节误差速度增益。
    lift_dq_max_far: float = 1.40  # 垂直抬升阶段远距离速度上限。
    lift_dq_max_near: float = 0.60  # 垂直抬升阶段近距离速度上限。
    lift_dq_pt1_tau: float = 0.010  # 垂直抬升阶段 PT1 时间常数。
    lift_dq_acc_limit: float = 24.0  # 垂直抬升阶段速度变化率限幅。
    lift_hold_pos_tol: float = 0.025  # 判定垂直抬升完成的位置容差，单位米。
    lift_hold_ori_tol_deg: float = 25.0  # 判定垂直抬升完成的姿态容差，单位度。
    gripper_open_force: float = 3.0  # 到达 RRT 终点后，开爪阶段使用的开爪力度参考值。
    gripper_close_force: float = 16.0  # 垂直下降到质心后，持续闭爪阶段使用的闭爪力度。
    gripper_close_steps: int = 24  # 进入持续闭爪阶段后，额外维持闭爪命令的 outer loop 步数。
    gripper_open_fraction: float = 1.0  # 开爪阶段目标张开比例，1.0 表示尽量全开。
    gripper_open_duration: float = 0.30  # 到达 RRT 终点后保持开爪的持续时间，单位秒。
    gripper_open_aperture_tol: float = 0.002  # 判定夹爪已基本张开的开口容差，单位米。
    gripper_open_velocity_tol: float = 0.010  # 判定夹爪开合已稳定的速度容差，单位米每秒。
    table_clearance: float = 0.11  # 桌面障碍物安全距离，单位米。
    table_weight: float = 380.0  # 桌面障碍物代价权重。
    cube_clearance: float = 0.045  # 方块障碍物安全距离，单位米。
    cube_weight: float = 260.0  # 方块障碍物代价权重。
    waypoint_tolerance: float = 0.18  # 判定全局路径路点到达的关节空间容差。
    waypoint_lookahead: int = 6  # 本地跟踪时向前预看的路点数量。
    path_to_pose_switch_distance: float = 0.0  # 保留给路径末端切换使用；当前模态切换点定义为抓取点。
    path_command_lookahead_scale: float = 1.6  # 路径命令前瞻距离系数。
    path_progress_filter: float = 0.55  # 路径命令关节目标的平滑滤波系数。
    goal_ik_samples: int = 768  # 目标位姿关节 IK 搜索采样数。
    goal_ik_iterations: int = 9  # 目标位姿关节 IK 搜索迭代数。
    rrt_max_iterations: int = 2200  # RRT-Connect 最大扩展轮数。
    rrt_step_size: float = 0.24  # RRT-Connect 单次扩展步长。
    rrt_goal_bias: float = 0.20  # RRT-Connect 目标偏置概率。
    rrt_edge_step: float = 0.08  # RRT 边碰撞检测插值步长。
    rrt_shortcut_passes: int = 160  # 路径平滑 shortcut 次数。
    waypoint_spacing: float = 0.22  # 全局路径重新采样的路点间距。
    far_pos_threshold: float = 0.18  # 远距离阶段速度调度阈值。
    near_pos_threshold: float = 0.10  # 近距离阶段速度调度阈值。
    q_error_dq_gain: float = 1.10  # 路径跟踪阶段由关节误差生成目标速度的增益。
    dq_max_far: float = 1.00  # 远距离阶段目标速度上限。
    dq_max_near: float = 0.25  # 近距离阶段目标速度上限。
    dq_pt1_tau: float = 0.030  # 路径跟踪阶段 PT1 时间常数。
    dq_acc_limit: float = 10.0  # 路径跟踪阶段速度变化率限幅。
    pose_q_error_dq_gain: float = 1.48  # 姿态对齐阶段关节误差速度增益。
    pose_dq_max_far: float = 1.12  # 姿态对齐阶段远距离速度上限。
    pose_dq_max_near: float = 0.26  # 姿态对齐阶段近距离速度上限。
    pose_dq_pt1_tau: float = 0.015  # 姿态对齐阶段 PT1 时间常数。
    pose_dq_acc_limit: float = 15.0  # 姿态对齐阶段速度变化率限幅。
    pose_local_jacobian_backend: str = "mujoco"  # pose local 修正阶段的 Jacobian 后端。
    pose_local_damping: float = 0.020  # pose local 修正阶段的阻尼。
    pose_local_orientation_weight: float = 0.85  # pose local 修正阶段的姿态误差权重。
    pose_local_max_delta_q: float = 0.012  # pose local 修正阶段单步关节增量限幅。
    pose_local_nullspace_gain: float = 0.72  # pose local 修正阶段的零空间增益。
    pose_local_position_weights: tuple[float, float, float] = (2.8, 2.8, 1.4)  # pose local 位置误差权重。
    pose_joint_target_filter: float = 0.82  # pose anchor 关节过渡阶段目标平滑系数。
    pose_joint_q_error_dq_gain: float = 1.20  # pose anchor 关节过渡阶段关节误差速度增益。
    pose_joint_dq_max_far: float = 0.80  # pose anchor 关节过渡阶段远距离速度上限。
    pose_joint_dq_max_near: float = 0.18  # pose anchor 关节过渡阶段近距离速度上限。
    pose_joint_dq_pt1_tau: float = 0.020  # pose anchor 关节过渡阶段 PT1 时间常数。
    pose_joint_dq_acc_limit: float = 12.0  # pose anchor 关节过渡阶段速度变化率限幅。
    pose_joint_error_far: float = 0.16  # pose anchor 关节过渡阶段远距离阈值。
    pose_joint_error_near: float = 0.05  # pose anchor 关节过渡阶段近距离阈值。
    pose_joint_servo_step_limit: float = 0.020  # pose anchor 关节过渡阶段单步关节步长限幅。
    log_contacts: bool = False  # 是否打印相关接触信息。
    stop_on_contact: bool = False  # 是否在接触时立即停止。
    record_video: bool = False  # 是否录制视频。
    video_path: Path | None = None  # 视频输出路径，为空则自动写入结果目录。
    video_fps: float = 30.0  # 视频帧率。
    video_width: int = 1280  # 视频宽度。
    video_height: int = 720  # 视频高度。
    video_camera: str = "left_arm_closeup"  # 录制视频时使用的摄像机名称。
    wait_for_start_key: bool = True  # 非 headless 模式下是否在监视器打开后等待按键再启动。
    start_key: str = " "  # 启动任务前等待的单字符按键，默认空格。
    headless: bool = True  # 是否无界面运行。


@dataclass
class PlotTrackingConfig:
    """运行日志绘图配置。"""

    run_dir: Path | None = None  # 指定某一次运行结果目录；为空时自动选最新结果。
    result_dir: Path = DEFAULT_RESULT_DIR  # 结果根目录。
    plot_dir: Path = DEFAULT_PLOT_DIR  # 图像输出根目录。


@dataclass
class MPPIPoseControllerConfig:
    """MPPI 位姿控制调试配置。"""

    scene: Path = DEFAULT_SCENE_PATH  # MuJoCo 场景路径。
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR  # PINN 检查点目录。
    predictor_backend: str = "trained"  # 位姿预测后端。
    target_transform: tuple[float, ...] | None = None  # 4x4 目标变换矩阵，按行展开为 16 个数。
    target_pos: tuple[float, float, float] = (0.0, 0.38, 0.24)  # 当未显式给变换矩阵时使用的位置目标。
    target_quat: tuple[float, float, float, float] | None = None  # 目标四元数，顺序为 w x y z。
    steps: int = 180  # 最大控制步数。
    dt: float = 0.05  # 可视化模式下的显示周期。
    horizon: int = 18  # MPPI 时域长度。
    samples: int = 512  # MPPI 采样数。
    iterations: int = 5  # MPPI 迭代数。
    temperature: float = 1.2  # MPPI softmax 温度。
    delta_q_limit: tuple[float, float, float, float, float, float, float] = (0.08,) * 7  # 每个关节的单步增量限幅。
    noise_sigma: tuple[float, float, float, float, float, float, float] = (0.04,) * 7  # 每个关节的采样噪声标准差。
    hold_steps: int = 25  # 达标后需要连续保持的步数。
    headless: bool = True  # 是否无界面运行。


@dataclass
class MujocoGenerateDataConfig:
    """MuJoCo 数据生成配置。"""

    xml_path: Path = DEFAULT_BIMANUAL_XML_PATH  # 生成数据时使用的 MuJoCo 模型路径。
    num_samples: int = 10000  # 采样条数。
    save_name: Path = DEFAULT_KINEMATIC_DATA_CSV  # 输出 CSV 路径。
    joint_step_deg: float = 5.0  # 各关节离散采样角度步长，单位度。
    progress_interval: int = 2000  # 每多少条打印一次进度。


@dataclass
class PinnTrainConfig:
    """PINN 训练配置。"""

    data_csv: Path = DEFAULT_DYNAMICS_DATA_CSV  # 训练数据 CSV。
    ckpt_dir: Path = DEFAULT_CHECKPOINT_DIR  # 模型权重与归一化参数保存目录。
    epochs: int = 150  # 训练轮数。
    batch_size: int = 256  # 批大小。
    lr: float = 1e-3  # 学习率。
    val_split: float = 0.2  # 验证集比例。
    shuffle_buffer: int = 10000  # 数据集打乱缓冲区大小。


@dataclass
class PinnEvalConfig:
    """PINN 评估配置。"""

    data_csv: Path = DEFAULT_DYNAMICS_DATA_CSV  # 评估数据 CSV。
    ckpt_dir: Path = DEFAULT_CHECKPOINT_DIR  # 模型权重目录。
    num_samples: int = 500  # 评估时读取的样本数。
    predict_batch_size: int = 256  # 前向推理批大小。
    show_plot: bool = True  # 是否弹出图窗。


@dataclass
class PredictorConfig:
    """PINN 推理器配置。"""

    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR  # TensorFlow 检查点目录。
    xml_path: Path = DEFAULT_BIMANUAL_XML_PATH  # 用于读取关节限位的 MuJoCo XML 路径。
    layers: tuple[int, int, int, int, int] = (7, 128, 128, 128, 69)  # PINN 网络层宽设置。
    predict_batch_size: int = 4096  # 批量推理默认批大小。


POSE_ANCHOR_SEARCH_CONFIGS = {
    "entry": {
        "num_samples": 384,  # 初次进入 pose align 时的搜索采样数。
        "num_iterations": 6,  # 初次进入 pose align 时的搜索迭代数。
        "position_weight": 860.0,  # 位置误差权重。
        "orientation_weight": 180.0,  # 姿态误差权重。
        "init_regularization": 0.030,  # 对当前初值的正则项。
        "center_regularization": 0.006,  # 对关节中心的正则项。
        "collision_weight": 0.30,  # 碰撞代价权重。
    },
    "refine_close": {
        "num_samples": 224,  # 接近目标后的细化采样数。
        "num_iterations": 4,  # 接近目标后的细化迭代数。
        "position_weight": 980.0,  # 位置误差权重。
        "orientation_weight": 220.0,  # 姿态误差权重。
        "init_regularization": 0.018,  # 对当前初值的正则项。
        "center_regularization": 0.004,  # 对关节中心的正则项。
        "collision_weight": 0.24,  # 碰撞代价权重。
    },
    "refine_final": {
        "num_samples": 192,  # 最终收敛阶段的采样数。
        "num_iterations": 4,  # 最终收敛阶段的迭代数。
        "position_weight": 1080.0,  # 位置误差权重。
        "orientation_weight": 280.0,  # 姿态误差权重。
        "init_regularization": 0.010,  # 对当前初值的正则项。
        "center_regularization": 0.003,  # 对关节中心的正则项。
        "collision_weight": 0.18,  # 碰撞代价权重。
    },
    "precision": {
        "num_samples": 128,
        "num_iterations": 3,
        "position_weight": 1220.0,
        "orientation_weight": 340.0,
        "init_regularization": 0.006,
        "center_regularization": 0.002,
        "collision_weight": 0.12,
    },
}


POSE_ANCHOR_REFINEMENT_CONFIGS = {
    "entry": {
        "position_weights": (6.0, 6.0, 2.2),
        "orientation_weight": 0.90,
        "orientation_fd_eps": 1e-4,
        "line_search_scales": (1.0, 0.6, 0.3, 0.15),
        "step_clip": 0.040,
        "damping": 0.080,
        "damping_min": 0.010,
        "damping_max": 0.300,
        "reference_regularization": 0.010,
        "nominal_regularization": 0.003,
        "collision_weight": 0.16,
        "nullspace_gain": 0.25,
        "target_pos_tol": 0.020,
        "target_ori_tol_deg": 6.0,
        "max_iterations": 10,
    },
    "refine_close": {
        "position_weights": (8.0, 8.0, 2.8),
        "orientation_weight": 1.15,
        "orientation_fd_eps": 1e-4,
        "line_search_scales": (1.0, 0.5, 0.25, 0.1),
        "step_clip": 0.030,
        "damping": 0.060,
        "damping_min": 0.008,
        "damping_max": 0.240,
        "reference_regularization": 0.008,
        "nominal_regularization": 0.0025,
        "collision_weight": 0.12,
        "nullspace_gain": 0.18,
        "target_pos_tol": 0.012,
        "target_ori_tol_deg": 4.0,
        "max_iterations": 12,
    },
    "refine_final": {
        "position_weights": (10.0, 10.0, 3.4),
        "orientation_weight": 1.45,
        "orientation_fd_eps": 1e-4,
        "line_search_scales": (1.0, 0.45, 0.2, 0.1),
        "step_clip": 0.020,
        "damping": 0.045,
        "damping_min": 0.006,
        "damping_max": 0.180,
        "reference_regularization": 0.005,
        "nominal_regularization": 0.0015,
        "collision_weight": 0.08,
        "nullspace_gain": 0.12,
        "target_pos_tol": 0.008,
        "target_ori_tol_deg": 2.8,
        "max_iterations": 14,
    },
    "precision": {
        "position_weights": (12.0, 12.0, 4.0),
        "orientation_weight": 1.80,
        "orientation_fd_eps": 1e-4,
        "line_search_scales": (1.0, 0.4, 0.2, 0.08),
        "step_clip": 0.014,
        "damping": 0.035,
        "damping_min": 0.004,
        "damping_max": 0.140,
        "reference_regularization": 0.003,
        "nominal_regularization": 0.001,
        "collision_weight": 0.05,
        "nullspace_gain": 0.08,
        "target_pos_tol": 0.004,
        "target_ori_tol_deg": 1.8,
        "max_iterations": 18,
    },
}


DEFAULT_HOVER_RUN_CONFIG = HoverRunnerConfig()
DEFAULT_PLOT_TRACKING_CONFIG = PlotTrackingConfig()
DEFAULT_MPPI_POSE_CONTROLLER_CONFIG = MPPIPoseControllerConfig()
DEFAULT_MUJOCO_GENERATE_DATA_CONFIG = MujocoGenerateDataConfig()
DEFAULT_PINN_TRAIN_CONFIG = PinnTrainConfig()
DEFAULT_PINN_EVAL_CONFIG = PinnEvalConfig()
DEFAULT_PREDICTOR_CONFIG = PredictorConfig()


def build_hover_run_config(**overrides) -> HoverRunnerConfig:
    """构造抓取任务配置副本。"""

    return replace(DEFAULT_HOVER_RUN_CONFIG, **overrides)


def build_plot_tracking_config(**overrides) -> PlotTrackingConfig:
    """构造日志绘图配置副本。"""

    return replace(DEFAULT_PLOT_TRACKING_CONFIG, **overrides)


def build_mppi_pose_controller_config(**overrides) -> MPPIPoseControllerConfig:
    """构造 MPPI 位姿控制调试配置副本。"""

    return replace(DEFAULT_MPPI_POSE_CONTROLLER_CONFIG, **overrides)


def build_mujoco_generate_data_config(**overrides) -> MujocoGenerateDataConfig:
    """构造 MuJoCo 数据生成配置副本。"""

    return replace(DEFAULT_MUJOCO_GENERATE_DATA_CONFIG, **overrides)


def build_pinn_train_config(**overrides) -> PinnTrainConfig:
    """构造 PINN 训练配置副本。"""

    return replace(DEFAULT_PINN_TRAIN_CONFIG, **overrides)


def build_pinn_eval_config(**overrides) -> PinnEvalConfig:
    """构造 PINN 评估配置副本。"""

    return replace(DEFAULT_PINN_EVAL_CONFIG, **overrides)


def build_predictor_config(**overrides) -> PredictorConfig:
    """构造 PINN 推理器配置副本。"""

    return replace(DEFAULT_PREDICTOR_CONFIG, **overrides)

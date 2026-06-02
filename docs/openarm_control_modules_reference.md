# openarm_control 主要模块技术文档

## 1. 文档范围

本文档面向 `/home/tomli/Workspace/zhuaqv/openarm_control` 下的主要业务模块，说明各模块的主要功能、输入输出、核心接口、调用示例和实现逻辑。

本文档重点覆盖抓取执行主链路：

```text
约束形成 -> 抓取预估 -> 目标场景生成 -> 位姿求解 -> MPPI 规划 -> 内环执行 -> 阶段切换
```

以下模块不单独展开，只在相关模块中作为辅助能力提到：

```text
openarm_control/grasp/viewer.py
openarm_control/trajectory_recording.py
openarm_control/analysis/plot_mppi_run_metrics.py
openarm_control/grasp/verification.py
openarm_control/scene_utils.py
```

这些模块主要用于显示、记录、回放、分析或通用查询，不是抓取核心控制链路。

## 2. 模块总览

| 序号 | 模块 | 文件范围 | 主要职责 |
|---:|---|---|---|
| 1 | 抓取状态机 | `grasp/pipeline.py`, `grasp/stages.py`, `grasp/types.py` | 完整抓取流程调度和阶段切换 |
| 2 | 约束形成与抓取预估 | `grasp/constraints.py`, `grasp/estimation.py` | 解析场景、抓取位姿、预抓取位姿和运行约束 |
| 3 | 目标场景生成 | `grasp/scene_targets.py`, `grasp/xml_utils.py` | 向 MuJoCo XML 写入目标位姿 body |
| 4 | 原子动作与运动基元 | `grasp/actions.py`, `grasp/motion_primitives.py`, `grasp/utils.py` | 封装最小动作、笛卡尔步进、附着和阶段判断 |
| 5 | 位姿求解器 | `solvers/pose_solver.py`, `solvers/ik.py`, `solvers/joint_target_search.py` | 统一封装 PINN、MPPI、局部 IK 和碰撞检查 |
| 6 | PINN 预测模型 | `learning/pinn_predictor.py` | 批量预测关节角对应的链节/TCP 位姿 |
| 7 | MPPI 优化器 | `optimizers/mppi.py` | 采样动作序列并输出下一步关节目标 |
| 8 | rollout 代价函数 | `costs/rollout_cost.py` | 评价 MPPI 采样轨迹的跟踪、平滑和碰撞代价 |
| 9 | 控制器 | `controllers/computed_torque.py`, `controllers/gripper.py` | 机械臂内环控制和夹爪控制 |
| 10 | 碰撞检查 | `collision/*.py` | 构建碰撞几何并检查关节状态/路径安全 |
| 11 | 机器人模型与状态 | `robot/*.py` | OpenArm 常量、MuJoCo ID、关节状态读写 |
| 12 | 位姿数学工具 | `math/pose.py` | 4x4 位姿、6D 姿态、姿态误差和坐标系转换 |
| 13 | 配置模块 | `config.py` | 默认路径、MPPI 参数、阶段阈值和运动约束 |

## 3. 抓取状态机模块

### 3.1 文件范围

```text
openarm_control/grasp/pipeline.py
openarm_control/grasp/stages.py
openarm_control/grasp/types.py
```

### 3.2 主要功能

抓取状态机模块负责执行一次完整抓取流程。它不负责命令行解析、不负责生成目标场景，而是在已经获得 `PregraspMPPIConfig` 后，加载 MuJoCo 场景、初始化求解器和控制器，并按照阶段状态机执行抓取。

状态机阶段为：

```text
pregrasp_align
  -> gripper_open
  -> descent_to_grasp
  -> gripper_close
  -> lift_after_grasp
```

### 3.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `config` | `PregraspMPPIConfig` | 抓取执行配置，包含场景路径、checkpoint、MPPI 参数、阶段阈值、记录配置 |
| `config.scene_path` | `Path` | 已生成的 MuJoCo XML 场景 |
| `config.target_body_name` | `str` | 预抓取控制目标 body 名称 |
| `config.descent_target_body_name` | `str` | 最终抓取控制目标 body 名称 |
| `config.motion_limits` | `MotionLimits` | TCP 和关节运动约束 |

### 3.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `GraspExecutionResult.converged` | `bool` | 是否成功完成抓取状态机 |
| `GraspExecutionResult.final_phase` | `str` | 结束时所在阶段 |
| `GraspExecutionResult.trajectory_path` | `Path | None` | 轨迹保存路径 |
| `GraspExecutionResult.final_pos_err` | `float` | 最终位置误差 |
| `GraspExecutionResult.final_ori_err_deg` | `float` | 最终姿态误差，单位 degree |

### 3.5 核心接口

```python
run_pipeline(config: PregraspMPPIConfig | None = None) -> GraspExecutionResult
```

功能：

1. 创建 `MPPIPoseSolver`；
2. 创建机械臂内环控制器；
3. 创建夹爪控制器；
4. 读取预抓取目标和最终抓取目标；
5. 在主循环中根据 `phase_name` 执行不同阶段动作；
6. 记录轨迹；
7. 保存结果并释放资源。

### 3.6 调用示例

```python
from openarm_control.config import build_pregrasp_mppi_config
from openarm_control.grasp.pipeline import run_pipeline

config = build_pregrasp_mppi_config(
    scene_path="scenes/generated/openarm_tabletop_mug_scene_tcp_targets.xml",
    record_trajectory=True,
    headless=True,
)

result = run_pipeline(config)
print(result.converged)
print(result.final_phase)
print(result.trajectory_path)
```

### 3.7 详细逻辑

`pregrasp_align` 阶段：

- 目标为预抓取位姿；
- 远距离使用 MPPI 规划下一关节目标；
- 近距离使用 PINN 局部 IK 精修；
- 局部 IK 路径不安全时回退 MPPI；
- 连续满足误差阈值或 plateau 接受条件后进入 `gripper_open`。

`gripper_open` 阶段：

- 机械臂保持 `hold_q`；
- 夹爪打开到最大开口；
- 检查夹爪开口和手指速度；
- 开口稳定后进入 `descent_to_grasp`。

`descent_to_grasp` 阶段：

- 从当前 TCP 到最终抓取位姿构造笛卡尔小目标；
- 每次只推进一个受限步长；
- 接近当前小目标时用局部 IK；
- 否则使用 MPPI；
- 下降进度完成且最终抓取误差达标后进入 `gripper_close`。

`gripper_close` 阶段：

- 机械臂保持 `hold_q`；
- 夹爪开口逐步收紧；
- 闭合到最小开口或接触稳定后进入 `lift_after_grasp`。

`lift_after_grasp` 阶段：

- 夹爪保持闭合；
- 从当前 TCP 沿世界 Z 轴抬升；
- 可选启用刚性附着；
- 抬升终点误差达标后返回成功结果。

## 4. 约束形成与抓取预估模块

### 4.1 文件范围

```text
openarm_control/grasp/constraints.py
openarm_control/grasp/estimation.py
```

### 4.2 主要功能

约束形成模块负责把命令行参数转换成一次抓取运行所需的确定配置。抓取预估模块负责读取抓取位姿，并生成最终抓取位姿、预抓取位姿、控制位姿。

该层输出的核心数据结构是：

```text
GraspRunSpec
GraspTargetSpec
```

### 4.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `args.scene_dir` | `Path` | 场景包目录 |
| `args.base_scene` | `Path | None` | 可选，显式指定基础 XML |
| `args.tcp_pose` | `Path | None` | 可选，显式指定抓取位姿文件 |
| `args.output_scene` | `Path | None` | 可选，显式指定输出 XML |
| `args.pregrasp_offset` | `float` | 预抓取后退距离 |
| `args.tcp_pose_index` | `int` | 当抓取位姿为 `(N,4,4)` 时选择第几个 |

### 4.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `GraspRunSpec` | dataclass | 运行约束集合 |
| `GraspTargetSpec.tcp_pose` | `np.ndarray(4,4)` | 最终抓取可视化位姿 |
| `GraspTargetSpec.pregrasp_pose` | `np.ndarray(4,4)` | 预抓取可视化位姿 |
| `GraspTargetSpec.tcp_control_pose` | `np.ndarray(4,4)` | 最终抓取控制位姿 |
| `GraspTargetSpec.pregrasp_control_pose` | `np.ndarray(4,4)` | 预抓取控制位姿 |

### 4.5 核心接口

```python
build_grasp_run_spec(args) -> GraspRunSpec
estimate_grasp_target(run_spec: GraspRunSpec) -> GraspTargetSpec
```

辅助接口：

```python
resolve_scene_dir(scene_dir)
infer_base_scene(scene_dir, explicit_base_scene=None)
resolve_tcp_pose_path(scene_dir, explicit_tcp_pose=None)
build_output_scene_path(base_scene, explicit_output_scene=None)
load_grasp_pose(path, pose_index=0)
build_pregrasp_pose(tcp_pose, offset_m)
apply_tcp_axis_mapping(pose, rotation_mapping)
```

### 4.6 调用示例

```python
from run_mug_grasp import parse_args
from openarm_control.grasp.constraints import build_grasp_run_spec
from openarm_control.grasp.estimation import estimate_grasp_target

args = parse_args([
    "--scene-dir",
    "scenes/bundles/openarm_tabletop_cole_mug_grasp_bundle",
])

run_spec = build_grasp_run_spec(args)
target_spec = estimate_grasp_target(run_spec)

print(run_spec.base_scene)
print(run_spec.tcp_pose_path)
print(target_spec.pregrasp_pose)
```

### 4.7 详细逻辑

路径解析规则：

1. 所有相对路径按项目根目录解释；
2. 如果用户显式传入 `--base-scene`，直接使用该 XML；
3. 如果未传入 `--base-scene`，场景包内必须能唯一推断 XML；
4. 如果未传入 `--tcp-pose`，默认使用 `<scene_dir>/best_tcp_pose.npy`；
5. 输出场景默认写到 `scenes/generated/<base_scene_stem>_tcp_targets.xml`。

预抓取位姿生成规则：

```text
pregrasp_position = tcp_position - pregrasp_offset * tcp_pose_visual_blue_axis
```

也就是沿最终抓取位姿可视化蓝轴的反方向后退。

TCP 轴映射规则：

```python
pose[:3, :3] = pose[:3, :3] @ rotation_mapping
```

当前默认映射为单位矩阵，即抓取位姿坐标轴与控制 TCP 坐标轴一一对应。

## 5. 目标场景生成模块

### 5.1 文件范围

```text
openarm_control/grasp/scene_targets.py
openarm_control/grasp/xml_utils.py
```

### 5.2 主要功能

目标场景生成模块负责基于原始 MuJoCo XML 生成带抓取目标的 XML。它会写入两类目标 body：

1. 可视化目标 body：带红绿蓝坐标轴，用于查看抓取位姿；
2. 控制目标 body：无几何体，只供控制器读取目标位姿。

### 5.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `run_spec.base_scene` | `Path` | 原始 MuJoCo XML |
| `run_spec.output_scene` | `Path` | 输出 XML |
| `target_spec.tcp_pose` | `np.ndarray(4,4)` | 最终抓取可视化位姿 |
| `target_spec.pregrasp_pose` | `np.ndarray(4,4)` | 预抓取可视化位姿 |
| `target_spec.tcp_control_pose` | `np.ndarray(4,4)` | 最终抓取控制位姿 |
| `target_spec.pregrasp_control_pose` | `np.ndarray(4,4)` | 预抓取控制位姿 |

### 5.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `output_scene` | `Path` | 生成后的 MuJoCo XML 路径 |
| XML 中的 `tcp_target_pose` | body | 最终抓取可视化目标 |
| XML 中的 `pregrasp_target_pose` | body | 预抓取可视化目标 |
| XML 中的 `tcp_control_target_pose` | body | 最终抓取控制目标 |
| XML 中的 `pregrasp_control_target_pose` | body | 预抓取控制目标 |

### 5.5 核心接口

```python
generate_target_scene(run_spec: GraspRunSpec, target_spec: GraspTargetSpec) -> Path
```

辅助接口：

```python
patch_left_gripper_position_actuators(root)
add_empty_pose_body(worldbody, body_name, position, quaternion)
add_pose_body(worldbody, body_name, position, quaternion, ...)
rewrite_asset_paths_relative_to_output(root, base_scene, output)
```

### 5.6 调用示例

```python
from openarm_control.grasp.scene_targets import generate_target_scene

generated_scene = generate_target_scene(run_spec, target_spec)
print(generated_scene)
```

### 5.7 详细逻辑

生成流程：

1. 将 4x4 位姿矩阵转换为 MuJoCo 使用的 `pos + quat(wxyz)`；
2. 解析基础 XML；
3. 删除旧的目标可视化 body，避免重复写入；
4. 将左手夹爪执行器改为 position actuator；
5. 写入可视化 `tcp_target_pose`；
6. 写入可视化 `pregrasp_target_pose`；
7. 写入隐藏 `tcp_control_target_pose`；
8. 写入隐藏 `pregrasp_control_target_pose`；
9. 重写资源相对路径；
10. 保存新 XML。

## 6. 原子动作与运动基元模块

### 6.1 文件范围

```text
openarm_control/grasp/actions.py
openarm_control/grasp/motion_primitives.py
openarm_control/grasp/utils.py
```

### 6.2 主要功能

该模块提供抓取状态机可复用的最小动作和运动基元。它不直接决定阶段切换，只提供“动作怎么执行”和“下一步目标怎么生成”。

### 6.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `inner_loop` | `LeftArmInnerLoopController` | 机械臂内环控制器 |
| `gripper` | `LeftGripperController` | 夹爪控制器 |
| `target_q` | `np.ndarray(7,)` | 目标关节角 |
| `hold_q` | `np.ndarray(7,)` | 保持用关节角 |
| `command_dt` | `float` | 控制周期 |
| `start_transform` | `np.ndarray(4,4)` | 笛卡尔段起点 |
| `final_transform` | `np.ndarray(4,4)` | 笛卡尔段终点 |
| `cartesian_step_m` | `float` | 每步最大笛卡尔位移 |

### 6.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `elapsed_time` | `float` | 内环执行推进的仿真时间 |
| `target_transform` | `np.ndarray(4,4)` | 当前笛卡尔小目标 |
| `progress` | `float` | 当前笛卡尔段完成比例 |
| `attachment` | `dict` | 可选刚性附着描述 |
| `bool` | `bool` | 阶段阈值判断结果 |

### 6.5 核心接口

原子动作：

```python
hold_arm_at_q(inner_loop, hold_q, command_dt, ...)
move_to_joint_target(inner_loop, target_q, command_dt, ...)
open_gripper(gripper)
close_gripper(gripper)
set_gripper_aperture(gripper, aperture)
```

运动基元：

```python
build_limited_cartesian_step_target(
    start_transform,
    final_transform,
    step_index,
    cartesian_step_m,
    limits=None,
    command_dt=None,
)
```

工具函数：

```python
apply_local_target_offset(transform, local_offset_xyz)
build_cartesian_step_target(start_transform, final_transform, step_index, cartesian_step_m)
make_body_attachment(solver, body_name, tcp_transform)
enforce_body_attachment(solver, attachment)
within_stage_tolerance(config, phase_name, pos_err, ori_err_deg)
pregrasp_plateau_ready(config, pos_delta, pos_err, ori_err_deg, stable_delta, mode_label)
```

### 6.6 调用示例

```python
from openarm_control.grasp.actions import move_to_joint_target, open_gripper
from openarm_control.grasp.motion_primitives import build_limited_cartesian_step_target

command_transform, progress = build_limited_cartesian_step_target(
    start_transform=descent_start_transform,
    final_transform=grasp_target_transform,
    step_index=stage_step,
    cartesian_step_m=0.003,
    limits=config.motion_limits,
    command_dt=config.command_dt,
)

move_to_joint_target(
    inner_loop,
    target_q=q_next,
    command_dt=config.command_dt,
    control_callback=lambda: open_gripper(gripper),
)
```

### 6.7 详细逻辑

原子动作模块保持最小原则：

- `hold_arm_at_q` 只负责保持当前关节角；
- `move_to_joint_target` 只负责执行一个关节目标；
- `open_gripper` 只负责夹爪全开；
- `close_gripper` 只负责夹爪全闭；
- `set_gripper_aperture` 只负责设置目标开口。

运动基元模块只生成目标，不直接控制机械臂。下降和抬升阶段都使用同一个笛卡尔插值逻辑，区别仅在起点、终点和步长不同。

## 7. 位姿求解器模块

### 7.1 文件范围

```text
openarm_control/solvers/pose_solver.py
openarm_control/solvers/ik.py
openarm_control/solvers/joint_target_search.py
```

### 7.2 主要功能

位姿求解器模块统一装配 MuJoCo、PINN、碰撞检查、目标关节搜索、MPPI 和局部 IK。抓取状态机只需要调用统一接口，不需要直接管理底层模型和优化器。

### 7.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `scene_path` | `Path | str` | 带目标 body 的 MuJoCo XML |
| `checkpoint_dir` | `Path | str` | PINN checkpoint 目录 |
| `target_transform` | `np.ndarray(4,4) | None` | 当前目标 TCP 位姿 |
| `q_current` | `np.ndarray(7,)` | 当前关节角 |
| `horizon` | `int` | MPPI 预测时域 |
| `num_samples` | `int` | MPPI 采样数 |
| `num_iterations` | `int` | MPPI 迭代数 |

### 7.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `q_next` | `np.ndarray(7,)` | 下一步关节目标 |
| `debug` | `dict` | MPPI 代价、采样参数、碰撞指标 |
| `q_refined` | `np.ndarray(7,)` | 局部 IK 精修结果 |
| `metrics` | `dict` | 关节路径碰撞安全指标 |

### 7.5 核心接口

```python
solver = MPPIPoseSolver(scene_path, checkpoint_dir, target_transform)

solver.get_current_q()
solver.set_joint_angles(q)
solver.get_current_tcp_transform()
solver.set_target_transform(target_transform)
solver.set_cost_evaluator(cost_evaluator)
solver.set_sampling_params(...)
solver.clear_target_joint(reset_nominal=True)
solver.solve_local_pose_target_q(q_init, ...)
solver.plan_next_joint_target(q_current)
solver.joint_motion_collision_metrics(q_start, q_end)
solver.close()
```

### 7.6 调用示例

```python
from openarm_control.solvers.pose_solver import MPPIPoseSolver

solver = MPPIPoseSolver(
    scene_path="scenes/generated/openarm_tabletop_mug_scene_tcp_targets.xml",
    checkpoint_dir="third_party/PINN_OpenArm_waihuan/openarm_pinn_model",
    target_transform=pregrasp_target_transform,
    horizon=14,
    num_samples=96,
    num_iterations=3,
)

q_current = solver.get_current_q()
q_next, debug = solver.plan_next_joint_target(q_current)
q_refined = solver.solve_local_pose_target_q(q_init=q_current)
```

### 7.7 详细逻辑

初始化阶段：

1. 加载 MuJoCo XML；
2. 创建 `mujoco.MjData`；
3. 加载 PINN predictor；
4. 解析左臂关节 id、qpos 索引和 dof 索引；
5. 收集桌面、场景物体、静态机器人碰撞点；
6. 创建 `JointSpaceCollisionChecker`；
7. 搜索目标位姿对应的候选关节角；
8. 创建 `MPPIController`；
9. 用目标关节角初始化 MPPI nominal action sequence。

规划阶段：

- `plan_next_joint_target` 调用 MPPI 输出下一步关节目标；
- `solve_local_pose_target_q` 在近距离阶段进行局部 IK；
- `joint_motion_collision_metrics` 检查从当前关节角到候选关节角的插值路径安全性。

## 8. PINN 预测模型模块

### 8.1 文件范围

```text
openarm_control/learning/pinn_predictor.py
```

### 8.2 主要功能

PINN 预测模型模块负责根据左臂 7 维关节角预测机器人链节和 TCP 位姿特征。该模型用于 MPPI 批量 rollout，也用于局部 IK 中的 TCP 位姿和雅可比计算。

### 8.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `checkpoint_dir` | `Path` | TensorFlow checkpoint 目录 |
| `xml_path` | `Path` | MuJoCo XML，用于读取关节限制 |
| `layers` | `tuple[int, ...]` | PINN 网络层结构 |
| `predict_batch_size` | `int` | 批量预测大小 |
| `q_batch` | `np.ndarray(B,7)` | 批量关节角 |

### 8.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `pose_batch` | `np.ndarray(B,69)` | 链节和 TCP 位姿特征 |
| `tcp_pos` | `np.ndarray(B,3)` | TCP 位置 |
| `tcp_rot6d` | `np.ndarray(B,6)` | TCP 6D 姿态 |
| `link_points` | `np.ndarray(B,N,3)` | 链节点位置 |
| `jacobian` | `np.ndarray(9,7)` | TCP 位姿特征对关节角的雅可比 |

### 8.5 核心接口

```python
Predictor(checkpoint_dir, xml_path, layers=(7, 128, 128, 128, 69), predict_batch_size=4096)
predict(q_batch)
extract_tcp_pose(pose_batch)
extract_link_points(pose_batch)
tcp_pose_jacobian(q)
```

### 8.6 调用示例

```python
from openarm_control.learning.pinn_predictor import Predictor

predictor = Predictor(
    checkpoint_dir="third_party/PINN_OpenArm_waihuan/openarm_pinn_model",
    xml_path="scenes/generated/openarm_tabletop_mug_scene_tcp_targets.xml",
)

pose_batch = predictor.predict(q_batch)
tcp_pos, tcp_rot6d = predictor.extract_tcp_pose(pose_batch)
```

### 8.7 详细逻辑

模型结构：

```text
7 -> 128 -> 128 -> 128 -> 69
```

输入为 7 维关节角，输出为 69 维位姿特征。输出包含多个链节和 TCP 的位置/姿态表示。模型使用 TensorFlow v1 graph/session 方式运行，初始化时恢复 checkpoint。

参数规模：

```text
参数量约 42,949
FP32 权重约 0.17 MB
checkpoint 文件夹约 628 KB
```

## 9. MPPI 优化器模块

### 9.1 文件范围

```text
openarm_control/optimizers/mppi.py
```

### 9.2 主要功能

MPPI 优化器在当前关节角附近采样多条动作序列，通过 PINN 批量预测未来 TCP 轨迹，并根据 rollout 代价函数计算权重，最后更新 nominal action sequence，输出下一步关节目标。

### 9.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `q_current` | `np.ndarray(7,)` | 当前关节角 |
| `predictor` | `Predictor` | PINN 预测器 |
| `target_pos` | `np.ndarray(3,)` | 目标 TCP 位置 |
| `target_rot6d` | `np.ndarray(6,)` | 目标 TCP 姿态 |
| `horizon` | `int` | 预测时域 |
| `num_samples` | `int` | 采样轨迹数量 |
| `num_iterations` | `int` | 每个控制周期迭代次数 |
| `delta_q_limit` | `np.ndarray(7,)` | 关节单步变化上限 |
| `noise_sigma` | `np.ndarray(7,)` | 采样噪声标准差 |

### 9.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `q_next` | `np.ndarray(7,)` | 下一控制周期关节目标 |
| `debug` | `dict` | MPPI 代价、终端误差、采样参数、分项代价 |

### 9.5 核心接口

```python
MPPIController(...)
set_target_pose(target_pos, target_rot6d)
set_target_transform(target_transform)
set_sampling_params(...)
set_target_joint(target_q)
prime_nominal_towards_joint(q_current, target_q)
command(q_current, ...)
```

### 9.6 调用示例

```python
q_next, debug = controller.command(q_current)
print(debug["best_cost"])
print(debug["terminal_pos_error"])
```

### 9.7 详细逻辑

每次调用 `command` 时：

1. 基于 `u_nominal` 生成高斯噪声动作序列；
2. 将动作序列限制在 `delta_q_limit` 内；
3. 从 `q_current` rollout 得到未来关节轨迹；
4. 调用 PINN 批量预测未来位姿；
5. 调用代价函数计算每条轨迹总代价；
6. 根据 softmax 权重更新 `u_nominal`；
7. 输出 `q_current + u_nominal[0]` 作为下一步关节目标；
8. 将 nominal 序列前移一位，实现 receding horizon。

默认预抓取阶段计算规模：

```text
96 samples * 14 horizon * 3 iterations = 4032 个 PINN 预测点 / 控制周期
```

## 10. rollout 代价函数模块

### 10.1 文件范围

```text
openarm_control/costs/rollout_cost.py
```

### 10.2 主要功能

rollout 代价函数模块用于评价 MPPI 采样轨迹。代价由目标跟踪、动作平滑、碰撞安全等部分组成。

### 10.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `q_rollouts` | `np.ndarray(S,H,7)` | S 条采样关节轨迹 |
| `action_rollouts` | `np.ndarray(S,H,7)` | S 条动作序列 |
| `pose_rollouts` | `np.ndarray(S,H,F)` | PINN 预测位姿 |
| `target_pos` | `np.ndarray(3,)` | 目标位置 |
| `target_rot6d` | `np.ndarray(6,)` | 目标姿态 |
| `table_obstacles` | `list[BoxObstacle]` | 桌面/箱体障碍物 |
| `static_robot_points` | `np.ndarray` | 静态障碍点 |
| `target_q` | `np.ndarray(7,) | None` | 可选目标关节锚点 |

### 10.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `total_cost` | `np.ndarray(S,)` | 每条 rollout 总代价 |
| `terminal_pos_error` | `np.ndarray(S,)` | 终端位置误差 |
| `terminal_ori_error` | `np.ndarray(S,)` | 终端姿态误差 |
| `component_costs` | `dict` | 分项代价 |

### 10.5 核心接口

```python
RolloutCostProfile(...)
RolloutCostEvaluator(profile)
RolloutCostEvaluator.compute(...)
build_pose_alignment_cost_evaluator()
build_descent_position_cost_evaluator()
```

### 10.6 调用示例

```python
from openarm_control.costs.rollout_cost import build_pose_alignment_cost_evaluator

evaluator = build_pose_alignment_cost_evaluator()
costs, pos_err, ori_err, details = evaluator.compute(
    q_rollouts=q_rollouts,
    action_rollouts=action_rollouts,
    pose_rollouts=pose_rollouts,
    predictor=predictor,
    target_pos=target_pos,
    target_rot6d=target_rot6d,
    table_obstacles=table_obstacles,
    static_robot_points=static_points,
    static_robot_radii=static_radii,
    left_root_pos=left_root_pos,
    left_chain_radii=left_chain_radii,
    tcp_attached_offsets_local=tcp_offsets,
    tcp_attached_radii=tcp_radii,
)
```

### 10.7 详细逻辑

总代价包含：

```text
total_cost = tracking_cost + action_smooth_cost + collision_safety_cost
```

`tracking_cost`：

- 位置运行代价；
- 位置终端代价；
- 姿态运行代价；
- 姿态终端代价；
- 可选目标关节锚点代价。

`action_smooth_cost`：

- 动作幅值惩罚；
- 相邻动作变化惩罚。

`collision_safety_cost`：

- 桌面/箱体障碍距离惩罚；
- 自碰撞惩罚；
- 静态障碍物惩罚；
- TCP 附着碰撞点惩罚。

## 11. 控制器模块

### 11.1 文件范围

```text
openarm_control/controllers/computed_torque.py
openarm_control/controllers/gripper.py
```

### 11.2 主要功能

控制器模块负责把状态机和求解器给出的目标转换为 MuJoCo 控制量。

### 11.3 计算力矩内环控制器

主要输入：

| 输入 | 类型 | 说明 |
|---|---|---|
| `model` | `mujoco.MjModel` | MuJoCo 模型 |
| `data` | `mujoco.MjData` | MuJoCo 状态 |
| `target_q` | `np.ndarray(N,)` | 目标关节角 |
| `target_dq` | `np.ndarray(N,)` | 目标关节速度 |
| `duration` | `float` | 执行时长 |

主要输出：

| 输出 | 类型 | 说明 |
|---|---|---|
| `torque` | `np.ndarray(N,)` | 关节控制力矩 |
| `elapsed_time` | `float` | 推进仿真时间 |

核心接口：

```python
get_joint_state()
compute_torque(target_q, target_dq)
apply_torque(torque)
step_to_joint_target(target_q, target_dq=None, duration=0.05, ...)
```

调用示例：

```python
from openarm_control.controllers.computed_torque import LeftArmInnerLoopController

inner_loop = LeftArmInnerLoopController(model, data)
inner_loop.step_to_joint_target(target_q=q_next, duration=0.10)
```

详细逻辑：

- 读取当前关节角和速度；
- 使用 PD 误差计算期望加速度；
- 通过 MuJoCo 质量矩阵计算惯性补偿；
- 加入 `qfrc_bias` 做重力/偏置补偿；
- 裁剪控制力矩到 actuator 控制范围；
- 每个仿真小步推进 `mujoco.mj_step`。

### 11.4 平行夹爪控制器

主要输入：

| 输入 | 类型 | 说明 |
|---|---|---|
| `model` | `mujoco.MjModel` | MuJoCo 模型 |
| `data` | `mujoco.MjData` | MuJoCo 状态 |
| `aperture_value` | `float` | 目标总开口 |

主要输出：

| 输出 | 类型 | 说明 |
|---|---|---|
| `aperture` | `float` | 当前夹爪总开口 |
| `q, dq` | `np.ndarray` | 夹爪关节角和速度 |

核心接口：

```python
get_joint_state()
get_aperture()
get_aperture_limits()
set_aperture_target(aperture_value)
set_fully_open()
set_fully_closed()
```

调用示例：

```python
from openarm_control.controllers.gripper import LeftGripperController

gripper = LeftGripperController(model, data)
gripper.set_fully_open()
gripper.set_aperture_target(0.035)
gripper.set_fully_closed()
```

详细逻辑：

- 夹爪总开口由两个手指关节角求和得到；
- 设置目标开口时，将总开口平均分配给多个手指执行器；
- 控制量会裁剪到执行器上下限。

## 12. 碰撞检查模块

### 12.1 文件范围

```text
openarm_control/collision/constants.py
openarm_control/collision/types.py
openarm_control/collision/geometry.py
openarm_control/collision/scene_obstacles.py
openarm_control/collision/joint_space_checker.py
```

### 12.2 主要功能

碰撞模块负责把机器人、场景和物体近似成点/半径/盒体障碍，并在关节空间中评估状态和路径是否安全。

### 12.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `model` | `mujoco.MjModel` | MuJoCo 模型 |
| `data` | `mujoco.MjData` | MuJoCo 状态 |
| `q_batch` | `np.ndarray(N,7)` | 待检查关节角 |
| `q_start` | `np.ndarray(7,)` | 路径起点 |
| `q_end` | `np.ndarray(7,)` | 路径终点 |
| `table_obstacles` | `list[BoxObstacle]` | 盒体障碍物 |
| `static_robot_points` | `np.ndarray` | 静态碰撞点 |

### 12.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `penalties` | `np.ndarray(N,)` | 碰撞惩罚 |
| `is_valid` | `bool` | 单状态是否安全 |
| `metrics` | `dict` | 路径最大/平均/终点碰撞惩罚和是否安全 |

### 12.5 核心接口

```python
BoxObstacle
point_aabb_distance(points, box)
build_dense_collision_points(chain_points, chain_radii)
collect_scene_object_obstacles(model, data)
collect_static_robot_obstacles(model, data)
JointSpaceCollisionChecker(...)
collision_penalty(q_batch)
is_state_valid(q)
segment_collision_metrics(q_start, q_end)
is_segment_valid(q_start, q_end)
```

### 12.6 调用示例

```python
metrics = solver.collision_checker.segment_collision_metrics(
    q_start=q_current,
    q_end=q_candidate,
)

if metrics["is_path_safe"]:
    q_next = q_candidate
```

### 12.7 详细逻辑

碰撞检查流程：

1. 使用 PINN 预测关节角对应的链节点和 TCP 位姿；
2. 将稀疏链节点插值成更密集的碰撞点；
3. 对桌面/盒体障碍计算点到 AABB 距离；
4. 对自碰撞 pair 计算链节点距离；
5. 对静态障碍点计算距离；
6. 将距离不足安全间隙的部分转换为惩罚；
7. 对路径插值采样，检查整条路径是否超过阈值。

## 13. 机器人模型与状态模块

### 13.1 文件范围

```text
openarm_control/robot/openarm_constants.py
openarm_control/robot/mujoco_ids.py
openarm_control/robot/openarm_state.py
```

### 13.2 主要功能

该模块提供 OpenArm 左臂和夹爪的名称常量、MuJoCo ID 解析、关节状态读取和写入函数。

### 13.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `model` | `mujoco.MjModel` | MuJoCo 模型 |
| `data` | `mujoco.MjData` | MuJoCo 状态 |
| `joint_names` | `list[str]` | 关节名称 |
| `actuator_names` | `list[str]` | 执行器名称 |
| `q` | `np.ndarray(7,)` | 左臂关节角 |
| `target_transform` | `np.ndarray(4,4)` | 目标 TCP 位姿 |

### 13.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `ids` | `dict` | joint_ids、actuator_ids、q_indices、dof_indices |
| `ctrl_mins/maxs` | `np.ndarray` | 执行器控制上下限 |
| `q_current` | `np.ndarray(7,)` | 当前左臂关节角 |
| `metrics` | `dict` | 位置误差和姿态误差 |

### 13.5 核心接口

```python
resolve_joint_actuator_ids(model, joint_names, actuator_names)
get_ctrl_limits(model, actuator_ids)
current_left_q(model, data)
set_left_arm_configuration(model, data, q, qpos_indices)
evaluate_model_target_pose_error(model, data, tcp_body_name, qpos_indices, q_candidate, target_transform)
```

### 13.6 调用示例

```python
from openarm_control.robot.mujoco_ids import resolve_joint_actuator_ids
from openarm_control.robot.openarm_state import current_left_q
from openarm_control.robot.openarm_constants import LEFT_JOINT_NAMES, LEFT_ACTUATOR_NAMES

ids = resolve_joint_actuator_ids(model, LEFT_JOINT_NAMES, LEFT_ACTUATOR_NAMES)
q_now = current_left_q(model, data)
```

### 13.7 详细逻辑

- `openarm_constants.py` 统一保存机器人 body、joint、actuator 名称；
- `mujoco_ids.py` 将名称解析为 MuJoCo id 和 qpos/qvel 索引；
- `openarm_state.py` 提供当前左臂关节读取、直接设置关节状态和候选关节误差评估。

## 14. 位姿数学工具模块

### 14.1 文件范围

```text
openarm_control/math/pose.py
```

### 14.2 主要功能

位姿数学模块负责 4x4 齐次变换、6D 姿态、姿态误差和坐标系转换，是 MPPI、IK 和状态机误差计算的基础工具。

### 14.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `transform` | `np.ndarray(4,4)` | 齐次变换 |
| `rot6d_batch` | `np.ndarray(N,6)` | 当前姿态 6D 表示 |
| `target_rot6d` | `np.ndarray(6,)` | 目标姿态 6D 表示 |
| `position_delta` | `np.ndarray(...,3)` | 位置误差 |
| `position_jacobian` | `np.ndarray(3,7)` | 位置雅可比 |

### 14.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `pos` | `np.ndarray(3,)` | 位姿位置 |
| `rot6d` | `np.ndarray(6,)` | 6D 姿态 |
| `rot` | `np.ndarray(...,3,3)` | 旋转矩阵 |
| `ori_err` | `np.ndarray(N,)` | 姿态角误差，单位 rad |
| `weighted_delta` | `np.ndarray(...,3)` | 指定坐标系下的位置误差 |

### 14.5 核心接口

```python
normalize(v)
rot6d_to_matrix(rot6d)
transform_to_pos_rot6d(transform)
orientation_error(rot6d_batch, target_rot6d)
orientation_error_vector(current_rot6d, target_rot6d)
express_position_delta(position_delta, target_rot6d, frame="world")
express_position_jacobian(position_jacobian, target_rot6d, frame="world")
```

### 14.6 调用示例

```python
from openarm_control.math.pose import transform_to_pos_rot6d, orientation_error

tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)

pos_err = float(np.linalg.norm(tcp_pos - target_pos))
ori_err_deg = float(np.degrees(orientation_error(tcp_rot6d[None, :], target_rot6d)[0]))
```

### 14.7 详细逻辑

6D 姿态表示由旋转矩阵前两列组成：

```text
rot6d = [R[:,0], R[:,1]]
```

恢复旋转矩阵时：

1. 归一化第一列得到 x 轴；
2. 通过叉乘得到 z 轴；
3. 再通过叉乘得到 y 轴；
4. 拼接为正交旋转矩阵。

姿态误差通过相对旋转矩阵的 trace 计算角度误差。

## 15. 配置模块

### 15.1 文件范围

```text
openarm_control/config.py
```

### 15.2 主要功能

配置模块集中定义默认路径、MPPI 参数、阶段超时、阶段阈值、夹爪阈值、抬升配置和轨迹记录配置。

### 15.3 主要输入

| 输入 | 类型 | 说明 |
|---|---|---|
| `overrides` | `dict` | 对默认配置的覆盖项 |
| `scene_path` | `Path` | 生成后的场景路径 |
| `checkpoint_dir` | `Path` | PINN checkpoint |
| `motion_limits` | `MotionLimits` | 运动约束 |

### 15.4 主要输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `PregraspMPPIConfig` | dataclass | 抓取执行配置 |

### 15.5 核心接口

```python
PregraspMPPIConfig
DEFAULT_PREGRASP_MPPI_CONFIG
build_pregrasp_mppi_config(**overrides)
```

### 15.6 调用示例

```python
from openarm_control.config import build_pregrasp_mppi_config

config = build_pregrasp_mppi_config(
    scene_path=generated_scene,
    samples=96,
    iterations=3,
    record_trajectory=True,
    headless=True,
)
```

### 15.7 详细逻辑

`PregraspMPPIConfig` 是不可变 dataclass。修改配置时不直接改默认对象，而是通过 `build_pregrasp_mppi_config(**overrides)` 生成一个替换后的新配置。

主要参数分组：

| 分组 | 参数 |
|---|---|
| 场景和模型路径 | `scene_path`, `checkpoint_dir` |
| 目标 body | `target_body_name`, `descent_target_body_name`, `tcp_body_name` |
| 状态机超时 | `max_steps`, `descent_max_steps`, `gripper_open_max_steps`, `gripper_close_max_steps`, `lift_max_steps` |
| MPPI 参数 | `horizon`, `samples`, `iterations`, `temperature`, `delta_q_limit`, `noise_sigma` |
| 阶段阈值 | `pos_tolerance`, `ori_tolerance_deg`, `descent_pos_tolerance`, `descent_ori_tolerance_deg` |
| 夹爪阈值 | `gripper_open_aperture_tol`, `gripper_close_aperture_tol`, `gripper_close_velocity_tol` |
| 抬升参数 | `lift_after_grasp`, `lift_height_m`, `lift_cartesian_step_m` |
| 记录与显示 | `record_trajectory`, `trajectory_dir`, `trajectory_path`, `headless`, `playback_fps` |

## 16. 模块调用关系

完整调用关系如下：

```text
run_mug_grasp.py
  -> grasp.constraints.build_grasp_run_spec()
  -> grasp.estimation.estimate_grasp_target()
  -> grasp.scene_targets.generate_target_scene()
  -> config.build_pregrasp_mppi_config()
  -> grasp.execution.execute_grasp()
  -> grasp.pipeline.run_pipeline()
      -> solvers.pose_solver.MPPIPoseSolver
          -> learning.pinn_predictor.Predictor
          -> optimizers.mppi.MPPIController
          -> costs.rollout_cost.RolloutCostEvaluator
          -> collision.joint_space_checker.JointSpaceCollisionChecker
      -> controllers.computed_torque.LeftArmInnerLoopController
      -> controllers.gripper.LeftGripperController
      -> grasp.actions.*
      -> grasp.motion_primitives.*
```

## 17. 维护建议

1. 修改抓取阶段顺序时，优先修改 `grasp/pipeline.py` 和 `grasp/stages.py`；
2. 修改场景包解析规则时，优先修改 `grasp/constraints.py`；
3. 修改抓取位姿和预抓取位姿生成方式时，优先修改 `grasp/estimation.py`；
4. 修改 MuJoCo XML 写入逻辑时，优先修改 `grasp/scene_targets.py` 和 `grasp/xml_utils.py`；
5. 修改 MPPI 采样逻辑时，优先修改 `optimizers/mppi.py`；
6. 修改代价权重时，优先修改 `costs/rollout_cost.py`；
7. 修改碰撞模型时，优先修改 `collision/scene_obstacles.py` 和 `collision/joint_space_checker.py`；
8. 修改控制器力矩或夹爪开口逻辑时，优先修改 `controllers/`；
9. 修改机器人命名或 MuJoCo ID 映射时，优先修改 `robot/`；
10. 修改姿态误差或坐标系表达时，优先修改 `math/pose.py`。

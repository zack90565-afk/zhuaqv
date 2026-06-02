# 前言

本文档用于说明 OpenArm 抓取端软件的模块组成、对外接口、功能流程、代码使用方式和更新记录。当前项目面向桌面物体抓取仿真，主要完成以下功能：

1. 根据场景包和抓取位姿生成 MuJoCo 目标场景；
2. 通过 PINN 运动学模型预测机械臂 TCP 位姿；
3. 通过 MPPI 采样优化器规划下一步关节目标；
4. 通过内环控制器和夹爪控制器执行抓取动作；
5. 保存轨迹文件，用于回放、分析和结果验证。

当前抓取流程分为：约束形成、抓取预估、抓取执行三个层次。执行阶段内部采用状态机组织，阶段顺序为：

```text
pregrasp_align -> gripper_open -> descent_to_grasp -> gripper_close -> lift_after_grasp
```

# 软件架构

## 2.1 控制器

### 2.1.1 计算力矩内环控制器

（1）结构组成

构造函数、状态读取函数、力矩计算函数、力矩写入函数、关节目标执行函数。

对应文件：

```text
openarm_control/controllers/computed_torque.py
```

核心类：

```text
ComputedTorqueController
LeftArmInnerLoopController
```

（2）对外接口

- 构造函数：

功能：用于初始化机械臂关节内环控制器。

输入包括：MuJoCo 模型 `model`、MuJoCo 状态 `data`、关节和执行器 id、比例增益 `kp`、微分增益 `kd`。

输出：控制器实例。

- 状态读取函数：

```python
get_joint_state()
```

功能：读取当前机械臂关节角和关节速度。

输入：无显式输入，内部读取 `data.qpos` 和 `data.qvel`。

输出：

```text
q   : np.ndarray(N,)，当前关节角
dq  : np.ndarray(N,)，当前关节速度
```

- 力矩计算函数：

```python
compute_torque(target_q, target_dq)
```

功能：根据目标关节角和目标关节速度计算控制力矩。该函数使用 MuJoCo 质量矩阵和偏置力做惯性/重力补偿。

输入包括：

```text
target_q   : np.ndarray(N,)，目标关节角
target_dq  : np.ndarray(N,)，目标关节速度
```

输出：

```text
torque     : np.ndarray(N,)，裁剪后的关节控制力矩
```

- 关节目标执行函数：

```python
step_to_joint_target(target_q, target_dq=None, duration=0.05, ...)
```

功能：在指定时间内将机械臂插值移动到目标关节角，并推进 MuJoCo 仿真。

输入包括：目标关节角、目标关节速度、执行时长、渲染回调、夹爪控制回调、轨迹记录回调。

输出：

```text
elapsed_time : float，实际推进仿真时间
```

（3）功能示例

```python
inner_loop = LeftArmInnerLoopController(model, data)
q_target = solver.get_current_q()
inner_loop.step_to_joint_target(q_target, duration=0.10)
```

### 2.1.2 平行夹爪控制器

（1）结构组成

构造函数、夹爪状态读取函数、开口读取函数、开口范围读取函数、指定开口控制函数、全开函数、全闭函数。

对应文件：

```text
openarm_control/controllers/gripper.py
```

核心类：

```text
ParallelGripperController
LeftGripperController
```

（2）对外接口

- 构造函数：

功能：用于初始化平行夹爪控制器。

输入包括：MuJoCo 模型 `model`、MuJoCo 状态 `data`、夹爪关节名称、夹爪执行器名称。

输出：控制器实例。

- 状态读取函数：

```python
get_joint_state()
```

功能：读取夹爪关节角和关节速度。

输出：

```text
q   : np.ndarray(N,)，夹爪关节角
dq  : np.ndarray(N,)，夹爪关节速度
```

- 开口控制函数：

```python
set_aperture_target(aperture_value)
```

功能：将总开口宽度转换为多个手指执行器目标，并写入 `data.ctrl`。

输入：

```text
aperture_value : float，目标夹爪总开口宽度
```

输出：无显式输出，直接修改 MuJoCo 控制量。

- 全开/全闭函数：

```python
set_fully_open()
set_fully_closed()
```

功能：将夹爪设置为最大开口或最小开口。

（3）功能示例

```python
gripper = LeftGripperController(model, data)
gripper.set_fully_open()
gripper.set_aperture_target(0.04)
gripper.set_fully_closed()
```

## 2.2 模型及模型调用

### 2.2.1 模型文件夹存储信息

当前抓取端使用 PINN 运动学预测模型，模型文件位于：

```text
third_party/PINN_OpenArm_waihuan/openarm_pinn_model
```

模型目录包含 TensorFlow checkpoint 文件：

```text
checkpoint
model.ckpt.data-00000-of-00001
model.ckpt.index
model.ckpt.meta
```

模型参数规模：

```text
网络结构：7 -> 128 -> 128 -> 128 -> 69
参数数量：约 42,949
FP32 权重：约 0.17 MB
checkpoint 文件夹：约 628 KB
```

### 2.2.2 PINN 运动学模型调用

（1）结构组成

模型初始化函数、checkpoint 解析函数、关节限制读取函数、批量预测函数、TCP 雅可比计算函数。

对应文件：

```text
openarm_control/learning/pinn_predictor.py
```

核心类：

```text
KinematicPINN
Predictor
```

（2）对外接口

- 构造函数：

```python
Predictor(checkpoint_dir, xml_path, layers=(7, 128, 128, 128, 69), predict_batch_size=4096)
```

功能：加载 TensorFlow graph、恢复 checkpoint、读取 MuJoCo 关节限制，并准备批量预测接口。

输入包括：

```text
checkpoint_dir      : Path，PINN checkpoint 目录或 checkpoint 文件
xml_path            : Path，MuJoCo XML 路径
layers              : tuple[int, ...]，网络层结构
predict_batch_size  : int，批量预测大小
```

输出：PINN 预测器实例。

- 预测函数：

```python
predict(q_batch)
```

功能：根据批量关节角预测各链节和 TCP 位姿特征。

输入：

```text
q_batch : np.ndarray(B, 7)，批量关节角
```

输出：

```text
pose    : np.ndarray(B, 69)，预测位姿特征
```

- TCP 雅可比函数：

功能：计算 TCP 位姿特征对关节角的局部梯度，用于局部 IK 精修。

输入：

```text
q : np.ndarray(7,)，当前关节角
```

输出：

```text
jacobian : np.ndarray(9, 7)，TCP 位置和 6D 姿态特征的雅可比矩阵
```

（3）接口统一要求

1. 模型输入统一使用 `numpy.ndarray`，不使用 Python list 作为业务接口输入；
2. 关节角输入形状统一为 `(B, 7)` 或 `(7,)`；
3. TCP 位姿内部统一使用位置 + 6D 姿态表示；
4. 如果后续接入 CNP 或其他模型，应增加适配层，使外部接口保持一致。

### 2.2.3 位姿求解器装配

（1）结构组成

场景加载、PINN 模型加载、碰撞信息收集、目标关节搜索、MPPI 控制器装配、局部 IK 接口、状态读取接口。

对应文件：

```text
openarm_control/solvers/pose_solver.py
```

核心类：

```text
MPPIPoseSolver
```

（2）对外接口

- 构造函数：

```python
MPPIPoseSolver(scene_path, checkpoint_dir, target_transform=None, horizon=18, num_samples=512, num_iterations=5, ...)
```

功能：加载 MuJoCo 场景和 PINN 模型，装配碰撞检查器、MPPI 控制器和局部 IK 求解器。

输入包括：场景路径、checkpoint 路径、目标 TCP 位姿、预测时域、采样数量、优化迭代次数、温度系数、关节步长限制、采样噪声。

输出：位姿求解器实例。

- 当前状态读取函数：

```python
get_current_q()
get_current_tcp_transform()
```

功能：读取当前左臂关节角和 TCP 齐次变换。

输出：

```text
q_current      : np.ndarray(7,)
tcp_transform  : np.ndarray(4, 4)
```

- 目标设置函数：

```python
set_target_transform(target_transform)
```

功能：设置当前阶段目标 TCP 位姿，并重新生成目标关节候选和 MPPI nominal 序列。

输入：

```text
target_transform : np.ndarray(4, 4)
```

- MPPI 规划函数：

```python
plan_next_joint_target(q_current)
```

功能：规划下一控制周期的关节目标。

输入：

```text
q_current : np.ndarray(7,)，当前关节角
```

输出：

```text
q_next : np.ndarray(7,)，下一步关节目标
debug  : dict，代价、碰撞、采样参数等调试信息
```

- 局部 IK 函数：

```python
solve_local_pose_target_q(q_init, ...)
```

功能：在当前目标附近进行局部位姿精修。

输入：初始关节角、位置权重、姿态权重、阻尼、最大关节变化量、碰撞检查器等。

输出：

```text
q_refined : np.ndarray(7,)，局部 IK 求解后的关节角
```

（3）功能示例

```python
solver = MPPIPoseSolver(scene_path, checkpoint_dir, target_transform)
q_current = solver.get_current_q()
q_next, debug = solver.plan_next_joint_target(q_current)
```

## 2.3 优化器

### 2.3.1 MPPI 优化器

（1）结构组成

构造函数、目标设置函数、采样参数设置函数、动作序列 rollout 函数、代价评估函数、控制命令函数。

对应文件：

```text
openarm_control/optimizers/mppi.py
```

核心类：

```text
MPPIController
```

（2）对外接口

- 构造函数：

功能：用于初始化 MPPI 采样优化器。

输入包括：PINN 预测器、关节上下限、预测时域、采样数、迭代次数、温度系数、关节步长限制、采样噪声、目标位置、目标姿态、障碍物信息、代价函数。

- 目标设置函数：

```python
set_target_pose(target_pos, target_rot6d)
set_target_transform(target_transform)
```

功能：设置 MPPI 当前追踪目标。

输入包括：

```text
target_pos       : np.ndarray(3,)，目标 TCP 位置
target_rot6d     : np.ndarray(6,)，目标 TCP 6D 姿态
target_transform : np.ndarray(4, 4)，目标齐次变换
```

- 采样参数设置函数：

```python
set_sampling_params(delta_q_limit=None, noise_sigma=None, temperature=None, num_samples=None, num_iterations=None)
```

功能：运行过程中调整 MPPI 采样参数。

可选输入包括：关节步长限制、噪声标准差、温度系数、采样数、迭代次数。

- 计算函数：

```python
command(q_current, ...)
```

功能：在当前关节角附近采样多条动作序列，调用 PINN 模型预测 rollout 位姿，计算代价并输出下一步关节目标。

输入：

```text
q_current : np.ndarray(7,)，当前关节角
```

输出：

```text
q_next : np.ndarray(7,)，下一控制周期关节目标
debug  : dict，总代价、分项代价、终端误差、采样参数
```

（3）当前参数规模

| 参数 | 当前典型值 | 说明 |
|---|---:|---|
| `horizon` | `14` | 预测时域 |
| `samples` | `96` | 每轮采样轨迹数 |
| `iterations` | `3` | 每个控制周期优化迭代数 |
| `command_dt` | `0.10 s` | 外层控制周期 |
| `delta_q_limit` | `0.055 rad` | 单周期关节步长限制 |
| `noise_sigma` | `0.018 rad` | 动作采样噪声 |

默认预抓取阶段单个控制周期约计算：

```text
96 * 14 * 3 = 4032 个 PINN 预测点
```

下降阶段更密集配置约计算：

```text
128 * 14 * 5 = 8960 个 PINN 预测点
```

（4）功能示例

```python
q_next, debug = controller.command(q_current)
```

## 2.4 代价函数

### 2.4.1 rollout 代价函数

（1）结构组成

代价配置、位置/姿态跟踪项、动作平滑项、碰撞安全项、目标关节项。

对应文件：

```text
openarm_control/costs/rollout_cost.py
```

（2）对外接口

- 构造函数或工厂函数：

```python
build_pose_alignment_cost_evaluator()
```

功能：构造位姿对齐代价评估器。

- 计算函数：

功能：对 MPPI rollout 进行评分。

输入包括：关节轨迹、动作轨迹、PINN 预测位姿、目标位置、目标姿态、障碍物信息、碰撞半径、目标关节等。

输出：

```text
costs                 : np.ndarray(S,)，每条采样轨迹总代价
terminal_pos_error    : np.ndarray(S,)，终端位置误差
terminal_ori_error    : np.ndarray(S,)，终端姿态误差
component_costs       : dict，分项代价
```

# 功能架构

## 3.1 抓取流程总览

当前抓取端总流程如下。

![总流程时序图](diagrams/grasp_01_total_flow_sequence.png)

流程说明：

1. 用户通过命令行启动 `run_mug_grasp.py`；
2. `constraints.py` 形成一次运行的固定约束；
3. `estimation.py` 读取最终抓取位姿并生成预抓取位姿；
4. `scene_targets.py` 生成带目标 body 的 MuJoCo 场景；
5. `execution.py` 调用抓取状态机；
6. `pipeline.py` 执行抓取流程；
7. 运行结束后输出结果和轨迹路径。

## 3.2 状态机初始化

![状态机初始化与主循环](diagrams/grasp_02_pipeline_init_sequence.png)

初始化阶段完成：

- 加载 MuJoCo model/data；
- 加载 PINN checkpoint；
- 初始化机械臂内环控制器；
- 初始化夹爪控制器；
- 读取预抓取目标和最终抓取目标；
- 创建轨迹记录器；
- 可选打开 MuJoCo viewer。

## 3.3 预抓取阶段

![预抓取对齐时序图](diagrams/grasp_03_pregrasp_align_sequence.png)

预抓取阶段控制目标是 `pregrasp_control_target_pose`。该目标由最终抓取位姿沿可视化蓝轴反方向后退得到，用于让夹爪先到达物体外侧的安全接近点。

该阶段求解策略：

- 距离目标较远时使用 MPPI；
- 距离和姿态误差较小时使用 PINN 局部 IK；
- 局部 IK 路径不安全时回退 MPPI；
- 连续满足误差阈值或 plateau 接受条件后进入夹爪打开阶段。

## 3.4 打开夹爪与下降阶段

![打开夹爪并下降时序图](diagrams/grasp_04_open_and_descent_sequence.png)

夹爪打开阶段：

- 机械臂保持当前关节角 `hold_q`；
- 夹爪目标设置为最大开口；
- 开口到位且速度稳定后进入下降阶段。

下降阶段：

- 从预抓取位姿到最终抓取位姿生成一系列受限笛卡尔小目标；
- 当前小目标接近时使用局部 IK；
- 未接近时使用 MPPI；
- 夹爪保持打开；
- 下降进度完成且最终抓取误差达标后进入闭合阶段。

## 3.5 闭合夹爪与抬升阶段

![闭合夹爪并抬升时序图](diagrams/grasp_05_close_and_lift_sequence.png)

闭合阶段：

- 机械臂保持当前关节角；
- 每个周期逐步减小夹爪目标开口；
- 闭合到最小开口或接触稳定后进入抬升阶段。

抬升阶段：

- 以当前 TCP 位姿为起点，沿世界 Z 轴生成抬升终点；
- 使用受限笛卡尔步长逐步抬升；
- 夹爪保持闭合；
- 如启用刚性附着，则物体在抬升阶段跟随 TCP；
- 抬升完成且误差达标后返回成功结果。

## 3.6 结束保存与资源释放

![结束保存与资源释放时序图](diagrams/grasp_06_finish_and_save_sequence.png)

结束阶段完成：

- 读取最终 TCP 位姿和最终关节角；
- 打印最终误差和阶段信息；
- 保存 `trajectory.npz`；
- 生成 `trajectory.csv`；
- 生成跟踪误差图和预抓取代价图；
- 关闭 viewer 和 solver；
- 返回 `GraspExecutionResult`。

## 3.7 阶段切换条件

![阶段切换状态图](diagrams/grasp_07_phase_transition_state.png)

| 阶段 | 成功切换条件 | 失败条件 |
|---|---|---|
| `pregrasp_align` | 严格误差阈值连续达标，或 plateau 接受条件达标 | `max_steps` 超时 |
| `gripper_open` | 夹爪开口接近最大且手指速度稳定 | `gripper_open_max_steps` 超时 |
| `descent_to_grasp` | 下降进度完成，最终抓取误差连续达标 | `descent_max_steps` 超时 |
| `gripper_close` | 闭合到最小开口，或目标开口到底且接触稳定 | `gripper_close_max_steps` 超时 |
| `lift_after_grasp` | 抬升进度完成，抬升终点误差连续达标 | `lift_max_steps` 超时 |

# 代码示例

## 4.1 默认场景运行

```bash
cd /home/tomli/Workspace/zhuaqv
conda activate pinn_openarm_gpu
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
python run_mug_grasp.py
```

## 4.2 指定场景包运行

```bash
python run_mug_grasp.py \
  --scene-dir scenes/bundles/openarm_tabletop_cole_mug_grasp_bundle
```

如果场景包中存在多个 XML，需要显式指定基础场景：

```bash
python run_mug_grasp.py \
  --scene-dir scenes/bundles/<scene_bundle> \
  --base-scene scenes/bundles/<scene_bundle>/<scene>.xml
```

## 4.3 打开 MuJoCo 实时 viewer

```bash
python run_mug_grasp.py --viewer
```

## 4.4 回放最新轨迹

```bash
python replay_mppi_trajectory.py
```

## 4.5 回放指定轨迹

```bash
python replay_mppi_trajectory.py trajectory_recordings/<run_dir>/trajectory.npz
```

## 4.6 约束形成接口示例

```python
from run_mug_grasp import parse_args
from openarm_control.grasp.constraints import build_grasp_run_spec

args = parse_args([
    "--scene-dir",
    "scenes/bundles/openarm_tabletop_cole_mug_grasp_bundle",
])
run_spec = build_grasp_run_spec(args)
print(run_spec.base_scene)
print(run_spec.tcp_pose_path)
```

## 4.7 抓取预估接口示例

```python
from openarm_control.grasp.estimation import estimate_grasp_target

target_spec = estimate_grasp_target(run_spec)
print(target_spec.tcp_pose)
print(target_spec.pregrasp_pose)
```

## 4.8 目标场景生成接口示例

```python
from openarm_control.grasp.scene_targets import generate_target_scene

generated_scene = generate_target_scene(run_spec, target_spec)
print(generated_scene)
```

## 4.9 抓取执行接口示例

```python
from run_mug_grasp import build_execution_config
from openarm_control.grasp.execution import execute_grasp

config = build_execution_config(run_spec, generated_scene)
result = execute_grasp(config)
print(result.converged)
print(result.trajectory_path)
```

# 参数规模与算力需求

| 项目 | 内容 |
|---|---|
| 参数规模 | 约 **4.3 万参数**。抓取端主要模型为运动学 PINN，网络结构为 `7-128-128-128-69`，参数量约 `42,949`，FP32 权重约 `0.17 MB`，checkpoint 文件约 `628 KB`。整体属于小规模模型。 |
| 算力需求 | **内存：** 建议 `4 GB` 以上，运行 MuJoCo 仿真、MPPI 采样、轨迹记录更稳定；最低约 `2 GB` 可运行轻量场景。<br>**显存：** 非必须，CPU 可运行；如使用 TensorFlow GPU，建议 `2 GB` 以上显存。当前模型很小，显存主要用于 TensorFlow/CUDA 运行时和批量预测缓存。<br>**存储：** 程序和模型本体需求很低，模型不足 `1 MB`；场景资源当前约 `313 MB`，轨迹记录当前约 `17 MB`，建议预留 `1-2 GB` 用于场景、日志、轨迹和图片结果。 |
| 数据来源 | 抓取位姿文件 `best_tcp_pose.npy` / `grasp_poses.npy`，MuJoCo 场景 XML 和 mesh 资源，机器人关节状态、TCP 位姿、夹爪状态，PINN 运动学预测数据，MPPI 采样轨迹，仿真接触/碰撞信息，运行后生成的 `trajectory.npz`、CSV 和误差曲线。 |

# 更新日志

## 6.1 软件更新日志

| 日期 | 模块 | 修改内容 | 修改目的 | 修改人 |
|---|---|---|---|---|
| 2026-05-19 | `openarm_control/grasp/` | 按约束形成、抓取预估、抓取执行、原子动作整理模块 | 提高抓取流程可读性和可维护性 | Codex |
| 2026-05-19 | `controllers/` | 将机械臂内环控制器和夹爪控制器拆分为独立模块 | 降低控制器混合职责 | Codex |
| 2026-05-19 | `optimizers/`、`solvers/`、`learning/` | 将 MPPI、位姿求解器、PINN 预测模型分离 | 统一模型调用和优化器接口 | Codex |
| 2026-05-19 | `docs/diagrams/` | 生成抓取流程时序图和状态图 | 形成可视化技术文档材料 | Codex |

## 6.2 文档更新日志

| 日期 | 文档 | 修改内容 | 修改目的 | 修改人 |
|---|---|---|---|---|
| 2026-05-19 | `docs/openarm_grasp_technical_document.md` | 按参考技术文档结构重写本文档 | 对齐“前言、软件架构、功能架构、代码示例、更新日志”格式 | Codex |

# OpenArm 抓取仿真整理说明

## 当前项目结构

```text
run_mug_grasp.py              # 推荐入口：生成目标场景并运行完整抓取
replay_mppi_trajectory.py     # 轨迹回放入口，默认回放 trajectory_recordings 下最新轨迹

openarm_control/
  config.py                   # 抓取执行参数、默认路径、运动约束
  scene_utils.py              # MuJoCo 场景/body 查询工具
  trajectory_recording.py     # 轨迹保存和回放数据结构
  controllers/                # 内环控制器、MPPI/IK 位姿控制器
  grasp/                      # 抓取业务逻辑，按最小模块拆分
  analysis/                   # 轨迹指标图生成
  learning/                   # PINN 模型预测封装

scenes/
  bundles/                    # 原始或手工调整后的场景包，每包包含 XML 和 best_tcp_pose.npy
  generated/                  # 自动生成的带 target body 的 MuJoCo XML

trajectory_recordings/        # 每次运行自动新建一个记录目录
experiments/                  # 已验证实验、历史轨迹和说明
datasets/                     # 抓取/放置候选数据
scripts/                      # 场景生成等离线工具
third_party/                  # 外部 PINN/OpenArm 依赖，不直接改业务逻辑
```

## 抓取代码分层

`openarm_control/grasp/` 现在按“约束形成、抓取预估、抓取执行、原子动作”拆分：

- `constraints.py`
  - 形成一次运行的确定约束：场景目录、基础 XML、抓取位姿文件、输出 XML、目标 body 名称、刚性附着 body、运动约束。
  - 命令行中的相对路径统一按项目根目录解析。
  - 如果场景包中有多个 XML，需要用 `--base-scene` 显式指定。

- `estimation.py`
  - 读取 `best_tcp_pose.npy`。
  - 校验 4x4 齐次变换。
  - 根据最终抓取位姿蓝轴反方向生成预抓取位姿。
  - 根据 TCP 轴映射生成隐藏控制目标位姿。

- `scene_targets.py`
  - 基于原始场景 XML 生成带目标 body 的场景。
  - 可视化 body：`tcp_target_pose`、`pregrasp_target_pose`。
  - 控制 body：`tcp_control_target_pose`、`pregrasp_control_target_pose`。

- `actions.py`
  - 最小原子动作封装：关节保持、关节目标移动、夹爪打开、夹爪闭合、夹爪目标开口。
  - 只保留会直接作用到机械臂或夹爪控制器的动作。

- `motion_primitives.py`
  - 运动基元：生成下降/抬升阶段的受限笛卡尔小目标。
  - TCP 速度限制入口在这里，当前默认参数保持与原先固定步长行为等价。

- `pipeline.py`
  - 抓取状态机，不再负责路径解析和目标场景生成。
  - 阶段顺序：`pregrasp_align` -> `gripper_open` -> `descent_to_grasp` -> `gripper_close` -> `lift_after_grasp`。

- `execution.py`
  - 执行层入口，当前委托 `pipeline.run_pipeline`，用于后续替换不同执行策略。

- `types.py`
  - 共享数据结构：`MotionLimits`、`GraspRunSpec`、`GraspTargetSpec`、`GraspExecutionResult`。

## 代码入口

- `run_mug_grasp.py`
  - 唯一推荐抓取运行入口。
  - 负责解析命令行、形成运行约束、估计预抓取位姿、生成目标场景、调用执行层。

- `openarm_control/grasp/pipeline.py`
  - 完整抓取状态机：
    - `pregrasp_align`
    - `gripper_open`
    - `descent_to_grasp`
    - `gripper_close`
    - `lift_after_grasp`

- `openarm_control/grasp/utils.py`
  - 位姿偏移、笛卡尔插值、阶段收敛判断、可选物体附着等工具函数。

- `openarm_control/grasp/verification.py`
  - 从保存的轨迹中统计物体是否真正被抬起、是否仍接触桌面。

## 场景副本约定

- `scenes/bundles/mug_base`
  - 原始杯子场景。

- `scenes/bundles/mug_modified`
  - 人工调整后的杯子场景和抓取位姿。

- `scenes/bundles/mug_physical_grasp`
  - 纯接触摩擦抓取调参场景。
  - 当前改动包括：
    - 夹爪位置执行器 `kp=600`
    - 杯子质量调整为 `0.35 kg`
    - 杯子碰撞几何 `condim=6`
    - 杯子碰撞摩擦 `friction="4 0.4 0.08"`

## 当前推荐纯物理抓取回放

该轨迹未启用物体附着近似，杯子通过接触摩擦被带离桌面。回放命令：

```bash
conda activate pinn_openarm
cd /home/tomli/Workspace/zhuaqv
python replay_mppi_trajectory.py \
  experiments/mug/successful_physical_grasp_20260511/trajectory.npz \
  --scene-path scenes/bundles/mug_physical_grasp/openarm_tabletop_mug_scene_pregrasp_ik_preview.xml
```

## 运行新的物理抓取仿真

```bash
conda activate pinn_openarm
cd /home/tomli/Workspace/zhuaqv
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
python run_mug_grasp.py
```

`run_mug_grasp.py` 默认使用 `scenes/bundles/mug_physical_grasp` 场景包，
并读取该目录下的 `best_tcp_pose.npy` 生成预抓取和最终抓取目标。
每次运行会在 `trajectory_recordings/` 下新建一个独立子目录，保存
`trajectory.npz`、`trajectory.csv` 和对应指标图。

运行其他场景包时传入 `--scene-dir`。例如 cole mug:

```bash
python run_mug_grasp.py \
  --scene-dir scenes/bundles/openarm_tabletop_cole_mug_grasp_bundle
```

如果一个场景包中有多个 XML，需要额外传入 `--base-scene` 明确指定基础场景。
如需实时 viewer，可加 `--viewer`。

回放最新轨迹：

```bash
python replay_mppi_trajectory.py
```

回放指定轨迹：

```bash
python replay_mppi_trajectory.py trajectory_recordings/<run_dir>/trajectory.npz
```

## 判断是否真正抓起

推荐使用 `openarm_control.grasp.verification.summarize_lift_from_trajectory` 检查：

- `lift_mug_delta[2]` 是否大于 0；
- `final_table_contacts` 是否为 0；
- `final_hand_object_contacts` 是否大于 0。

这比只看 TCP 是否抬升更可靠。

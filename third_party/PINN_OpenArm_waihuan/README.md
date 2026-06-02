# PINN OpenArm Waihuan

本项目用于 OpenArm 左臂在 MuJoCo 场景中的外环控制、PINN 位姿预测、RRT 全局规划、MPPI 双模态局部规划，以及日志与结果分析。

当前工程已经完成模块化整理，核心实现集中在 `openarm_control/` 包下。项目已经取消命令行参数解析器，所有运行、训练、绘图、数据生成相关参数统一放在 `openarm_control/config.py` 中管理。

当前默认参数已经切回 `scene.xml` 中的上方抓取任务，默认会直接执行“RRT 全局规划 + MPPI 双模态局部规划”的上方抓取流程。

## 1. 项目结构

```text
PINN_OpenArm_waihuan/
├─ assets/                         # MuJoCo 场景、模型资源
├─ openarm_pinn_model/             # 训练得到的 PINN 检查点
├─ openarm_control/                # 核心功能包
│  ├─ analysis/                    # 日志分析与绘图
│  ├─ controllers/                 # MPPI、内环控制、历史抓取 FSM、轨迹插值
│  ├─ learning/                    # PINN 模型、训练、推理封装
│  ├─ planning/                    # 全局关节路径规划
│  ├─ runtime/                     # CSV 日志、仿真视频
│  ├─ config.py                    # 项目统一配置中心
│  ├─ hover_runner.py              # 左臂外环主流程
│  ├─ logging_utils.py             # 外环日志回调辅助
│  ├─ path_utils.py                # 关节路径弧长与投影工具
│  ├─ pose_alignment.py            # 末端姿态对齐策略
│  └─ scene_utils.py               # 场景与几何辅助函数
├─ scripts/                        # 独立工具脚本
│  └─ mujoco_generate_data.py      # MuJoCo 数据采样
├─ run_mppi_above_cube.py          # 抓取任务启动入口
├─ PINN_model.py                   # PINN 模型兼容入口
├─ PINN_train_main.py              # PINN 训练兼容入口
├─ plot_tracking_csv.py            # 日志绘图兼容入口
└─ mujoco_generate_data.py         # 数据生成兼容入口
```

## 2. 模块职责

- `openarm_control/controllers/`
  负责控制链路核心逻辑，包括 MPPI 位姿控制器、左臂内环控制器、历史抓取 FSM、关节指令速度规划和轨迹插值。

- `openarm_control/planning/`
  负责全局关节路径规划与碰撞检查，主要用于外环进入末端姿态对齐前的全局引导。

- `openarm_control/learning/`
  负责 PINN 模型定义、训练、评估以及推理封装，供控制模块作为末端位姿预测器使用。

- `openarm_control/runtime/`
  负责运行期配套能力，包括 CSV 日志记录和 MuJoCo 仿真视频录制。

- `openarm_control/analysis/`
  负责读取运行日志并绘制轨迹、误差和代价变化图。

- `openarm_control/config.py`
  负责统一维护项目中的所有主要参数，包括抓取任务、绘图、MPPI 调试、MuJoCo 数据生成、PINN 训练、PINN 评估和推理器默认配置。

## 3. 运行环境

推荐使用 Conda 环境：

```powershell
conda activate pinn_env
```

常见依赖包括：

- Python
- `numpy`
- `mujoco`
- `pandas`
- `matplotlib`
- `tensorflow`
- `Pillow`

如果直接调用 `pinn_env` 的 `python.exe`，建议把 Conda 环境的 DLL 路径加入 `PATH`，避免 `mujoco.dll` 或底层运行库找不到：

```powershell
$env:PATH='D:\anaconda\envs\pinn_env;D:\anaconda\envs\pinn_env\Library\mingw-w64\bin;D:\anaconda\envs\pinn_env\Library\usr\bin;D:\anaconda\envs\pinn_env\Library\bin;D:\anaconda\envs\pinn_env\Scripts;' + $env:PATH
```

## 4. 参数管理方式

### 4.1 统一配置文件

项目不再使用 `argparse` 命令行参数解析器。

所有主要参数统一定义在：

- `openarm_control/config.py`

该文件中已经按功能划分了多个配置对象，例如：

- `HoverRunnerConfig`
  抓取任务主流程参数。

  当前最常用的抓取相关参数包括：

  - `top_grasp_height`
    上方抓取点相对方块中心的高度偏置。

- `PlotTrackingConfig`
  日志绘图参数。

- `MPPIPoseControllerConfig`
  MPPI 位姿控制调试参数。

- `MujocoGenerateDataConfig`
  MuJoCo 数据生成参数。

- `PinnTrainConfig`
  PINN 训练参数。

- `PinnEvalConfig`
  PINN 评估参数。

- `PredictorConfig`
  PINN 推理器默认参数。

### 4.2 修改参数的推荐方式

推荐直接编辑 `openarm_control/config.py` 中的默认配置，或者在入口脚本里通过构造函数做局部覆盖。

例如在 `run_mppi_above_cube.py` 中：

```python
from openarm_control.config import build_hover_run_config
from openarm_control.hover_runner import main

config = build_hover_run_config(
    top_grasp_height=0.08,
    headless=False,
    record_video=False,
)

if __name__ == "__main__":
    main(config=config)
```

## 5. 常用命令

下面这些命令不依赖命令行参数解析器，主要用于启动对应入口脚本。

### 5.1 运行抓取任务

```powershell
conda activate pinn_env
python run_mppi_above_cube.py
```

说明：

- 实际运行参数来自 `run_mppi_above_cube.py` 中构造的 `config`。
- 当前默认主流程为“RRT 全局规划到上方抓取点 + MPPI 双模态局部规划”，不再进入 FSM。
- 如果需要改抓取高度、录像、是否显示监视器等选项，请直接修改 `run_mppi_above_cube.py` 或 `openarm_control/config.py`。

### 5.2 使用 GPU 打开监视器运行抓取任务

先把 `run_mppi_above_cube.py` 里的配置改成：

```python
config = build_hover_run_config(
    top_grasp_height=0.08,
    headless=False,
)
```

然后执行：

```powershell
conda activate pinn_env
$env:PATH='D:\anaconda\envs\pinn_env;D:\anaconda\envs\pinn_env\Library\mingw-w64\bin;D:\anaconda\envs\pinn_env\Library\usr\bin;D:\anaconda\envs\pinn_env\Library\bin;D:\anaconda\envs\pinn_env\Scripts;' + $env:PATH
python run_mppi_above_cube.py
```

### 5.3 使用 CPU 无界面运行抓取任务

先把 `run_mppi_above_cube.py` 里的配置改成：

```python
config = build_hover_run_config(
    top_grasp_height=0.08,
    headless=True,
)
```

然后执行：

```powershell
conda activate pinn_env
$env:OPENARM_FORCE_CPU='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PATH='D:\anaconda\envs\pinn_env;D:\anaconda\envs\pinn_env\Library\mingw-w64\bin;D:\anaconda\envs\pinn_env\Library\usr\bin;D:\anaconda\envs\pinn_env\Library\bin;D:\anaconda\envs\pinn_env\Scripts;' + $env:PATH
python run_mppi_above_cube.py
```

### 5.4 生成 MuJoCo 数据

```powershell
conda activate pinn_env
python mujoco_generate_data.py
```

默认参数来自：

- `openarm_control/config.py` 中的 `DEFAULT_MUJOCO_GENERATE_DATA_CONFIG`

### 5.5 训练 PINN

```powershell
conda activate pinn_env
python PINN_train_main.py
```

默认参数来自：

- `openarm_control/config.py` 中的 `DEFAULT_PINN_TRAIN_CONFIG`

### 5.6 评估并绘图

`python PINN_train_main.py` 的兼容入口会先训练，再执行评估绘图。

如果只想在 Python 中单独调用评估模块，可以使用：

```powershell
conda activate pinn_env
python -c "from openarm_control.config import DEFAULT_PINN_EVAL_CONFIG; from openarm_control.learning.PINN_train_main import evaluate_and_plot_results; evaluate_and_plot_results(config=DEFAULT_PINN_EVAL_CONFIG)"
```

### 5.7 绘制运行日志

```powershell
conda activate pinn_env
python plot_tracking_csv.py
```

默认会读取：

- `openarm_control/config.py` 中的 `DEFAULT_PLOT_TRACKING_CONFIG`

如果想临时指定某个结果目录，可用一条 Python 命令覆盖配置：

```powershell
conda activate pinn_env
python -c "from pathlib import Path; from openarm_control.config import build_plot_tracking_config; from openarm_control.analysis.plot_tracking_csv import main; main(config=build_plot_tracking_config(run_dir=Path('result/20260330_145205_375724')))"
```

### 5.8 调试 MPPI 位姿控制器

```powershell
conda activate pinn_env
python -c "from openarm_control.config import DEFAULT_MPPI_POSE_CONTROLLER_CONFIG; from openarm_control.controllers.mppi_pose_controller import main; main(config=DEFAULT_MPPI_POSE_CONTROLLER_CONFIG)"
```

## 6. 推荐工作流

### 工作流 A：重新训练并验证 PINN

1. 先修改 `openarm_control/config.py` 中的数据生成和训练参数。
2. 执行 `python mujoco_generate_data.py` 生成或更新训练数据。
3. 执行 `python PINN_train_main.py` 完成训练与评估。
4. 检查 `openarm_pinn_model/` 中的权重和评估结果图。

### 工作流 B：直接运行抓取任务

1. 确认 `assets/`、`openarm_pinn_model/` 和 `openarm_control/config.py` 中的路径配置正确。
2. 在 `run_mppi_above_cube.py` 中设置好本次运行的 `config`，尤其是 `top_grasp_height` 和监视器/录像相关参数。
3. 执行 `python run_mppi_above_cube.py`。
4. 运行结束后，使用 `python plot_tracking_csv.py` 分析结果。

## 7. 兼容入口说明

根目录下以下文件目前仍作为兼容入口保留：

- `PINN_model.py`
- `PINN_train_main.py`
- `plot_tracking_csv.py`
- `mujoco_generate_data.py`
- `run_mppi_above_cube.py`

它们的作用是：

- 保持旧工程结构下的调用习惯。
- 把实际逻辑转发到 `openarm_control/` 中的模块实现。
- 让你可以继续直接运行根目录脚本，同时逐步把参数维护收敛到统一配置文件。

## 8. 维护建议

- 新增参数时，优先写入 `openarm_control/config.py`，不要再分散到脚本里单独维护。
- 新增控制逻辑时，优先放入 `openarm_control/controllers/`。
- 新增训练或推理逻辑时，优先放入 `openarm_control/learning/`。
- 新增分析脚本时，优先放入 `openarm_control/analysis/` 或 `scripts/`。
- 根目录尽量只保留说明文件、兼容入口和必要资源，避免再次堆积实现脚本。

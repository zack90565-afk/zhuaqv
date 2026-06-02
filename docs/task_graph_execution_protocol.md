# 操作图与执行端交互协议说明

## 1. 文档目的

本文档说明外部操作图如何调用本项目执行端，以及每个抓取/放置原子动作的前置条件、执行参数和后置条件。

当前执行端入口位于：

```text
openarm_control/task_graph/
```

核心接口为：

```python
GraphActionExecutor.query_action()
GraphActionExecutor.execute_action()
```

操作图不应直接调用 `pipeline.py`、`MPPIPoseSolver` 或夹爪/内环控制器。操作图只与 `task_graph` 层通信。

## 2. 两阶段通信流程

通信分为两个阶段。

### 2.1 第一阶段：前置条件问询

操作图先向执行端发送问询信号，询问某个动作当前是否可以执行。

```text
操作图 -> 执行端：ActionQueryRequest
执行端 -> 操作图：ActionQueryResponse
```

该阶段只检查条件，不执行真实机器人/仿真动作。

### 2.2 第二阶段：动作执行

如果第一阶段返回 `can_execute=True`，操作图再发送动作执行信号。

```text
操作图 -> 执行端：ActionExecuteRequest
执行端 -> 操作图：ActionExecuteResponse
```

该阶段会执行动作，并返回动作是否完成、产生了哪些后置条件、当前条件集合和执行指标。

## 3. 协议数据结构

### 3.1 ActionQueryRequest

操作图发送给执行端的前置条件问询。

| 字段 | 类型 | 说明 |
|---|---|---|
| `action_name` | `str` | 要问询的动作名称 |
| `query_type` | `str` | 问询类型，默认 `precondition_check` |
| `payload` | `dict` | 可选扩展参数 |

示例：

```python
ActionQueryRequest(
    action_name="approach_grasp_object",
    query_type="precondition_check",
)
```

### 3.2 ActionQueryResponse

执行端返回给操作图的前置条件状态。

| 字段 | 类型 | 说明 |
|---|---|---|
| `action_name` | `str` | 动作名称 |
| `query_type` | `str` | 问询类型 |
| `can_execute` | `bool` | 前置条件是否全部满足 |
| `satisfied_preconditions` | `tuple[Condition, ...]` | 已满足的前置条件 |
| `missing_preconditions` | `tuple[Condition, ...]` | 尚未满足的前置条件 |
| `current_conditions` | `tuple[Condition, ...]` | 执行端当前条件集合 |

示例返回：

```python
{
    "action_name": "approach_grasp_object",
    "query_type": "precondition_check",
    "can_execute": False,
    "satisfied_preconditions": [],
    "missing_preconditions": [
        "grasp_path_clear",
        "grasp_pose_ready",
        "gripper_empty",
        "object_graspable",
        "pregrasp_pose_ready"
    ],
    "current_conditions": [
        "system_online",
        "task_dispatched"
    ]
}
```

### 3.3 ActionExecuteRequest

操作图发送给执行端的动作执行请求。

| 字段 | 类型 | 说明 |
|---|---|---|
| `action_name` | `str` | 要执行的动作名称 |
| `execution_type` | `str` | 执行类型，默认 `execute` |
| `subject` | `str \| None` | 执行主体，例如 `left_arm` |
| `object` | `str \| None` | 操作对象，例如 `target_object` |
| `target` | `str \| None` | 目标，例如 `pregrasp_pose` 或 `place_pose` |
| `constraints` | `dict` | 执行约束，例如速度、避碰、区域约束 |
| `payload` | `dict` | 可选扩展参数 |

示例：

```python
ActionExecuteRequest(
    action_name="approach_grasp_object",
    execution_type="execute",
    subject="left_arm",
    object="target_object",
    target="pregrasp_pose",
    constraints={},
)
```

### 3.4 ActionExecuteResponse

执行端返回给操作图的动作完成情况。

| 字段 | 类型 | 说明 |
|---|---|---|
| `action_name` | `str` | 动作名称 |
| `execution_type` | `str` | 执行类型 |
| `completed` | `bool` | 动作是否完成 |
| `emitted_postconditions` | `tuple[Condition, ...]` | 动作完成后发送的后置条件 |
| `current_conditions` | `tuple[Condition, ...]` | 执行端当前条件集合 |
| `failed_reason` | `str \| None` | 失败原因 |
| `metrics` | `dict` | 执行指标，例如轨迹路径、最终误差 |
| `events` | `tuple[dict, ...]` | 底层状态机事件 |

示例返回：

```python
{
    "action_name": "approach_grasp_object",
    "execution_type": "execute",
    "completed": True,
    "emitted_postconditions": [
        "gripper_open",
        "reached_pregrasp_pose"
    ],
    "current_conditions": [
        "gripper_open",
        "reached_pregrasp_pose",
        "system_online",
        "task_dispatched"
    ],
    "failed_reason": None,
    "metrics": {
        "trajectory_path": "trajectory_recordings/..."
    },
    "events": []
}
```

## 4. 操作图调用模板

外部操作图应按以下模板调用执行端。

```python
from run_mug_grasp import build_execution_config, parse_args
from openarm_control.task_graph import (
    ActionContext,
    ActionExecuteRequest,
    ActionQueryRequest,
    Condition,
    GraphActionExecutor,
    build_default_pick_and_place_actions,
)

args = parse_args([
    "--scene-dir",
    "scenes/bundles/openarm_tabletop_nescafe_grasp_bundle",
])

context = ActionContext(
    args=args,
    execution_config_builder=build_execution_config,
    metadata={
        "assume_grasp_path_clear": True,
        "assume_place_region_available": True,
    },
)

executor = GraphActionExecutor(
    actions=build_default_pick_and_place_actions(),
    initial_conditions={
        Condition.SYSTEM_ONLINE,
        Condition.TASK_DISPATCHED,
    },
)

action_name = "start_pick_and_place"

query = executor.query_action(ActionQueryRequest(action_name=action_name))
if query.can_execute:
    response = executor.execute_action(
        ActionExecuteRequest(
            action_name=action_name,
            execution_type="execute",
            subject="left_arm",
            object="target_object",
            target="task_target",
            constraints={},
        ),
        context,
    )
else:
    print("missing:", query.missing_preconditions)
```

完整示例脚本：

```text
scripts/run_pick_and_place_graph_example.py
```

运行：

```bash
cd /home/tomli/Workspace/zhuaqv
conda activate pinn_openarm_gpu
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

python scripts/run_pick_and_place_graph_example.py \
  --scene-dir scenes/bundles/openarm_tabletop_nescafe_grasp_bundle
```

## 5. 原子动作总览

| 动作名称 | 主要功能 | 当前状态 |
|---|---|---|
| `start_pick_and_place` | 启动抓取放置任务链 | 已实现 |
| `generate_grasp_pose` | 生成抓取位姿、预抓取位姿和执行配置 | 已实现 |
| `approach_grasp_object` | 靠近抓取对象，到达预抓取位姿并打开夹爪 | 已实现 |
| `grasp_target_object` | 到达抓取位姿，闭爪并确认持有目标 | 已实现 |
| `move_to_place_region` | 抬升目标并移动到预放置区域 | 已实现 |
| `place_target_object` | 下降到放置位姿并开爪释放 | 已实现 |
| `return_arm_home` | 机械臂回位 | 已实现 |
| `clear_obstacle` | 推移或清理障碍物 | 未实现，占位 |
| `execute_pick_and_place_chain` | 兼容旧版完整链动作 | 保留兼容，不建议操作图直接使用 |

## 6. 原子动作详细说明

### 6.1 start_pick_and_place

功能：启动 Pick And Place 主任务链。

前置条件：

```text
无
```

执行请求建议：

```python
ActionExecuteRequest(
    action_name="start_pick_and_place",
    subject="task_graph",
    object="pick_and_place_task",
    target=None,
)
```

后置条件：

```text
system_online
task_dispatched
gripper_empty
```

### 6.2 generate_grasp_pose

功能：根据场景包解析抓取位姿，生成预抓取位姿，写入 MuJoCo 目标场景，并构造执行配置。

前置条件：

```text
system_online
task_dispatched
```

执行请求建议：

```python
ActionExecuteRequest(
    action_name="generate_grasp_pose",
    subject="perception_or_planning",
    object="target_object",
    target="grasp_pose",
)
```

后置条件：

```text
grasp_pose_ready
pregrasp_pose_ready
object_graspable
grasp_path_clear
place_region_available
```

说明：

`grasp_path_clear` 和 `place_region_available` 目前由 `ActionContext.metadata` 控制：

```python
metadata={
    "assume_grasp_path_clear": True,
    "assume_place_region_available": True,
}
```

如果后续接入真实清障/区域检测模块，应由独立动作产生这两个条件。

### 6.3 approach_grasp_object

功能：靠近抓取对象，到达预抓取位姿，并打开夹爪。

前置条件：

```text
grasp_pose_ready
pregrasp_pose_ready
object_graspable
grasp_path_clear
gripper_empty
```

执行请求建议：

```python
ActionExecuteRequest(
    action_name="approach_grasp_object",
    subject="left_arm",
    object="target_object",
    target="pregrasp_pose",
    constraints={
        "avoid_collision": True,
        "use_pinn_mppi": True,
    },
)
```

后置条件：

```text
reached_pregrasp_pose
gripper_open
```

### 6.4 grasp_target_object

功能：从预抓取位姿下降到抓取位姿，闭合夹爪，并确认夹爪闭合或接触稳定。

前置条件：

```text
reached_pregrasp_pose
gripper_open
object_graspable
```

执行请求建议：

```python
ActionExecuteRequest(
    action_name="grasp_target_object",
    subject="left_gripper",
    object="target_object",
    target="grasp_pose",
    constraints={
        "close_until_contact_stable": True,
    },
)
```

后置条件：

```text
reached_grasp_pose
gripper_closed_or_contact_stable
object_held
```

### 6.5 move_to_place_region

功能：保持夹持目标，完成抬升，并移动到预放置位姿。

前置条件：

```text
object_held
place_region_available
```

执行请求建议：

```python
ActionExecuteRequest(
    action_name="move_to_place_region",
    subject="left_arm",
    object="target_object",
    target="preplace_pose",
    constraints={
        "keep_object_attached": True,
        "avoid_collision": True,
    },
)
```

后置条件：

```text
lift_completed
reached_preplace_pose
```

### 6.6 place_target_object

功能：从预放置位姿下降到放置位姿，解除物体附着，并缓慢开爪释放。

前置条件：

```text
reached_preplace_pose
object_held
place_region_available
```

执行请求建议：

```python
ActionExecuteRequest(
    action_name="place_target_object",
    subject="left_gripper",
    object="target_object",
    target="place_pose",
    constraints={
        "release_slowly": True,
    },
)
```

后置条件：

```text
reached_place_pose
object_placed
gripper_empty
release_completed
```

### 6.7 return_arm_home

功能：机械臂回位。

前置条件：

```text
object_placed
gripper_empty
release_completed
```

后置条件：

```text
arm_returned_home
```

说明：

```text
该动作确认底层 pipeline 已完成 return_home 阶段，并接收 arm_returned_home 后置条件。
当前回位目标默认为仿真加载时左臂初始关节角。
```

### 6.8 clear_obstacle

功能：当抓取路径不满足或存在障碍物时，执行推移清障动作。

前置条件：

```text
system_online
task_dispatched
```

后置条件：

```text
grasp_path_clear
```

当前状态：

```text
未实现。调用会返回 action_not_implemented。
```

## 7. 推荐操作图主链

当前已支持的主链：

```text
start_pick_and_place
  -> generate_grasp_pose
  -> approach_grasp_object
  -> grasp_target_object
  -> move_to_place_region
  -> return_arm_home
```

## 8. 候选动作检索逻辑

当某动作前置条件不满足时，操作图可根据 `missing_preconditions` 检索候选动作。

示例：如果 `approach_grasp_object` 缺少：

```text
grasp_path_clear
```

则操作图可以检索能产生 `grasp_path_clear` 的动作：

```text
clear_obstacle
```

当前 `clear_obstacle` 还未实现，因此执行端会返回：

```text
action_not_implemented
```

## 9. 当前实现限制

当前 `task_graph` 已经提供操作图原子动作接口，但底层执行仍复用连续 `pipeline.py`。

实际行为：

```text
approach_grasp_object 第一次触发底层完整 pipeline
grasp_target_object / move_to_place_region / place_target_object 根据 pipeline 已回传事件确认后置条件
```

也就是说，当前接口已经符合操作图的动作/条件通信形式，但底层物理执行还不是逐动作暂停/恢复。若要做到完全图式执行，需要继续把 `pipeline.py` 拆成可单步运行的执行 runtime。

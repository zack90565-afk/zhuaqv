# OperationMap 与抓取执行端对接方案

## 1. 解析结论

目标路径：

```text
/home/tomli/Workspace/zhuaqv/OperationMap
```

当前该目录不是操作图业务源码目录，而是一个 Windows/Conda Python 环境拷贝。

主要证据：

```text
OperationMap/python.exe
OperationMap/python311.dll
OperationMap/DLLs/
OperationMap/Lib/
OperationMap/Library/
OperationMap/Scripts/
OperationMap/conda-meta/
```

`OperationMap/conda-meta/history` 显示该环境由如下命令创建：

```text
conda create -y -p E:\anaconda3\envs\OperationMap python=3.11 matplotlib networkx
```

`site-packages` 中主要是通用依赖：

```text
PyQt6
matplotlib
networkx
numpy
pillow
tornado
...
```

未发现独立的操作图业务包、节点类、边类、动作调度类或通信客户端代码。

因此结论是：

```text
当前 OperationMap 目录本身不包含可直接对接抓取执行端的操作图源码。
```

如果你的真实操作图源码在其他目录，需要将源码路径提供出来，或者把源码放到该目录外层，而不是只提供 Python 环境目录。

## 2. 是否支持与当前抓取端通信

当前不支持直接通信。

原因如下：

1. 当前抓取端协议是 Python 内部 API：

   ```python
   GraphActionExecutor.query_action()
   GraphActionExecutor.execute_action()
   ```

   它还不是 HTTP、WebSocket、TCP 或 ROS 服务。

2. `OperationMap` 目录没有发现调用上述 API 的业务代码。

3. `OperationMap` 是 Windows Python 环境，当前抓取仿真运行在 Linux/WSL 的 `pinn_openarm_gpu` 环境，二者不适合直接共享进程内对象。

4. 当前抓取端依赖 MuJoCo、TensorFlow/PINN、GPU 环境，操作图端不应直接 import 抓取仿真模块。

推荐结论：

```text
OperationMap 作为操作图客户端；
zhuaqv 抓取端作为执行服务端；
二者通过 JSON over HTTP 或 WebSocket 通信。
```

## 3. 推荐总体架构

```text
OperationMap 操作图
  |
  |  JSON 请求/响应
  v
抓取执行服务 task_graph_execution_server
  |
  |  Python 内部调用
  v
GraphActionExecutor
  |
  |  ActionContext / ActionQueryRequest / ActionExecuteRequest
  v
openarm_control.grasp pipeline
```

操作图端只负责：

```text
1. 维护操作图节点和条件；
2. 选择下一动作；
3. 发送前置条件问询；
4. 在可执行时发送执行请求；
5. 根据执行端返回的后置条件更新图状态。
```

抓取执行端负责：

```text
1. 保存当前 session 的 ActionContext；
2. 保存当前 ConditionStore；
3. 检查动作前置条件；
4. 执行动作；
5. 返回动作完成情况、后置条件、轨迹路径和错误信息。
```

## 4. 当前抓取端已具备的协议

协议文件：

```text
openarm_control/task_graph/protocol.py
```

执行器文件：

```text
openarm_control/task_graph/executor.py
```

当前已有两阶段接口：

```python
executor.query_action(ActionQueryRequest(...))
executor.execute_action(ActionExecuteRequest(...), context)
```

### 4.1 第一阶段：前置条件问询

操作图发送：

```json
{
  "action_name": "approach_grasp_object",
  "query_type": "precondition_check",
  "payload": {}
}
```

执行端返回：

```json
{
  "action_name": "approach_grasp_object",
  "query_type": "precondition_check",
  "can_execute": false,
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

### 4.2 第二阶段：动作执行

操作图发送：

```json
{
  "action_name": "approach_grasp_object",
  "execution_type": "execute",
  "subject": "left_arm",
  "object": "target_object",
  "target": "pregrasp_pose",
  "constraints": {
    "avoid_collision": true,
    "use_pinn_mppi": true
  },
  "payload": {}
}
```

执行端返回：

```json
{
  "action_name": "approach_grasp_object",
  "execution_type": "execute",
  "completed": true,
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
  "failed_reason": null,
  "metrics": {
    "trajectory_path": "trajectory_recordings/..."
  },
  "events": []
}
```

## 5. 操作图动作映射

建议 OperationMap 的动作节点名称与抓取端动作名称按下表映射。

| 操作图动作语义 | 抓取端 action_name | 当前状态 |
|---|---|---|
| 启动执行链 | `start_pick_and_place` | 已实现 |
| 生成抓取位姿 | `generate_grasp_pose` | 已实现 |
| 靠近抓取对象 | `approach_grasp_object` | 已实现 |
| 抓取目标对象 | `grasp_target_object` | 已实现 |
| 移动到放置位置 | `move_to_place_region` | 已实现 |
| 放置目标对象 | `place_target_object` | 已实现 |
| 机械臂回位 | `return_arm_home` | 已实现 |
| 清理遮挡物 | `clear_obstacle` | 未实现，占位 |

当前推荐主链：

```text
start_pick_and_place
  -> generate_grasp_pose
  -> approach_grasp_object
  -> grasp_target_object
  -> move_to_place_region
  -> place_target_object
  -> return_arm_home
```

## 6. 操作图端需要修改的内容

由于当前 `OperationMap` 目录没有发现业务源码，下面按通用操作图程序给出需要新增的模块。

### 6.1 新增执行端客户端

建议新增：

```text
operation_map/execution_client.py
```

功能：

```text
1. create_session(scene_dir, ...)
2. query_action(session_id, action_name)
3. execute_action(session_id, action_name, subject, object, target, constraints)
4. get_conditions(session_id)
5. close_session(session_id)
```

Python 示例：

```python
import requests


class GraspExecutionClient:
    def __init__(self, base_url="http://127.0.0.1:8765"):
        self.base_url = base_url.rstrip("/")

    def create_session(self, scene_dir):
        response = requests.post(
            f"{self.base_url}/sessions",
            json={"scene_dir": scene_dir},
            timeout=10,
        )
        response.raise_for_status()
        return response.json()["session_id"]

    def query_action(self, session_id, action_name):
        response = requests.post(
            f"{self.base_url}/sessions/{session_id}/query",
            json={
                "action_name": action_name,
                "query_type": "precondition_check",
                "payload": {},
            },
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    def execute_action(self, session_id, action_name, subject=None, object=None, target=None, constraints=None):
        response = requests.post(
            f"{self.base_url}/sessions/{session_id}/execute",
            json={
                "action_name": action_name,
                "execution_type": "execute",
                "subject": subject,
                "object": object,
                "target": target,
                "constraints": {} if constraints is None else constraints,
                "payload": {},
            },
            timeout=None,
        )
        response.raise_for_status()
        return response.json()
```

### 6.2 修改操作图调度逻辑

每个动作节点触发时，不应直接认为动作可执行，而应先问询执行端。

伪代码：

```python
def run_action_node(node):
    action_name = node.action_name

    query = client.query_action(session_id, action_name)
    node.precondition_status = query

    if not query["can_execute"]:
        missing = query["missing_preconditions"]
        candidate_actions = find_actions_that_can_produce(missing)
        show_candidate_actions(candidate_actions)
        return

    result = client.execute_action(
        session_id=session_id,
        action_name=action_name,
        subject=node.subject,
        object=node.object,
        target=node.target,
        constraints=node.constraints,
    )

    if result["completed"]:
        graph_state.add_conditions(result["emitted_postconditions"])
        mark_node_finished(node)
    else:
        mark_node_failed(node, result["failed_reason"])
```

### 6.3 增加条件到动作的反向索引

用于实现“前置条件不满足时检索候选动作”。

示例：

```python
POSTCONDITION_TO_ACTIONS = {
    "grasp_pose_ready": ["generate_grasp_pose"],
    "pregrasp_pose_ready": ["generate_grasp_pose"],
    "object_graspable": ["generate_grasp_pose"],
    "grasp_path_clear": ["generate_grasp_pose", "clear_obstacle"],
    "gripper_open": ["approach_grasp_object"],
    "reached_pregrasp_pose": ["approach_grasp_object"],
    "object_held": ["grasp_target_object"],
    "reached_preplace_pose": ["move_to_place_region"],
    "object_placed": ["place_target_object"],
    "release_completed": ["place_target_object"],
}
```

当某动作缺少前置条件：

```text
grasp_path_clear
```

操作图可以检索候选动作：

```text
generate_grasp_pose
clear_obstacle
```

注意：`clear_obstacle` 当前只是占位，执行会返回 `action_not_implemented`。

### 6.4 UI 状态显示建议

每个动作节点建议显示四类状态：

```text
idle
precondition_failed
running
completed
failed
```

每个前置条件建议显示三类状态：

```text
satisfied
missing
unknown
```

执行端返回的 `current_conditions` 可以作为全局条件栏显示。

## 7. 抓取端需要新增的内容

当前抓取端已有 Python 内部协议，但还缺少网络服务封装。

建议新增：

```text
openarm_control/task_graph/server.py
scripts/task_graph_execution_server.py
```

### 7.1 服务端接口设计

建议 HTTP JSON 接口如下。

#### 创建 session

```text
POST /sessions
```

请求：

```json
{
  "scene_dir": "scenes/bundles/openarm_tabletop_nescafe_grasp_bundle",
  "base_scene": null,
  "tcp_pose": null,
  "viewer": false
}
```

返回：

```json
{
  "session_id": "..."
}
```

#### 查询动作是否可执行

```text
POST /sessions/{session_id}/query
```

请求体使用 `ActionQueryRequest`。

返回体使用 `ActionQueryResponse.to_dict()`。

#### 执行动作

```text
POST /sessions/{session_id}/execute
```

请求体使用 `ActionExecuteRequest`。

返回体使用 `ActionExecuteResponse.to_dict()`。

#### 获取当前条件

```text
GET /sessions/{session_id}/conditions
```

返回：

```json
{
  "current_conditions": [
    "system_online",
    "task_dispatched"
  ]
}
```

#### 获取事件日志

```text
GET /sessions/{session_id}/events
```

返回：

```json
{
  "events": []
}
```

### 7.2 服务启动方式

建议命令：

```bash
cd /home/tomli/Workspace/zhuaqv
conda activate pinn_openarm_gpu
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

python scripts/task_graph_execution_server.py \
  --host 127.0.0.1 \
  --port 8765
```

## 8. 推荐对接步骤

### 步骤 1：确认 OperationMap 真实源码位置

当前路径只看到环境文件。需要确认是否存在类似：

```text
OperationMap/src/
OperationMap/main.py
OperationMap/app.py
OperationMap/*.py
```

如果没有，需要先找回操作图业务源码。

### 步骤 2：在抓取端新增 HTTP 服务

封装当前 `GraphActionExecutor`：

```text
openarm_control/task_graph/server.py
scripts/task_graph_execution_server.py
```

服务端内部为每个 session 保存：

```python
{
    "executor": GraphActionExecutor(...),
    "context": ActionContext(...),
}
```

### 步骤 3：在 OperationMap 增加客户端

新增：

```text
execution_client.py
```

负责发送：

```text
query_action
execute_action
```

### 步骤 4：把操作图节点 action_name 统一为抓取端动作名

例如：

```text
靠近抓取对象 -> approach_grasp_object
抓取目标对象 -> grasp_target_object
移动到放置位置 -> move_to_place_region
放置目标对象 -> place_target_object
```

### 步骤 5：接入候选动作检索

当返回：

```json
{
  "can_execute": false,
  "missing_preconditions": ["grasp_path_clear"]
}
```

操作图在广义图中检索可产生 `grasp_path_clear` 的动作，例如：

```text
clear_obstacle
```

### 步骤 6：联调主链

联调顺序：

```text
start_pick_and_place
generate_grasp_pose
approach_grasp_object
grasp_target_object
move_to_place_region
place_target_object
```

每一步都应执行：

```text
query -> execute -> update current_conditions
```

## 9. 当前风险和限制

1. 当前 `approach_grasp_object` 会触发底层完整 pipeline。

   也就是说，操作图接口已经是原子动作形式，但底层执行还不是逐动作暂停/恢复。

2. `clear_obstacle` 未实现。

   操作图可以检索到它，但执行会返回：

   ```text
   action_not_implemented
   ```

3. `return_arm_home` 已实现为放置释放后的 pipeline 回位阶段，默认回到仿真加载时左臂初始关节角。

4. 如果 OperationMap 运行在 Windows，抓取端运行在 WSL/Linux，建议使用 `127.0.0.1` 或主机局域网 IP 联通；必要时需要确认防火墙和 WSL 端口映射。

5. 执行动作可能耗时较长。第一版可以使用同步 HTTP，后续建议升级为 job 模式：

   ```text
   POST /execute -> job_id
   GET /jobs/{job_id} -> running/completed/failed
   ```

## 10. 最小可行对接版本

最小版本只需要实现三个接口：

```text
POST /sessions
POST /sessions/{session_id}/query
POST /sessions/{session_id}/execute
```

OperationMap 只需要按如下流程调用：

```text
1. create_session
2. 对每个动作节点：
   a. query
   b. 如果 can_execute=True，则 execute
   c. 如果 can_execute=False，则根据 missing_preconditions 检索候选动作
3. 把 execute 返回的 emitted_postconditions 写回操作图状态
```

该最小版本即可与当前抓取端通信。

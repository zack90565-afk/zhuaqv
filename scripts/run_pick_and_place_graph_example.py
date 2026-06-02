from __future__ import annotations

"""操作图调用抓取/放置动作的完整示例。

该脚本模拟外部操作图调度器：
1. 创建条件仓库；
2. 按动作名称调用动作；
3. 检查动作前置条件；
4. 接收动作完成后置条件；
5. 读取底层抓取状态机回传的阶段事件。
"""

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_mug_grasp import build_execution_config, parse_args
from openarm_control.task_graph import (
    ActionContext,
    ActionExecuteRequest,
    ActionExecuteResponse,
    ActionResult,
    ActionQueryRequest,
    ActionQueryResponse,
    Condition,
    GraphActionExecutor,
    build_default_pick_and_place_actions,
)


DEFAULT_PICK_AND_PLACE_SEQUENCE = [
    "start_pick_and_place",
    "generate_grasp_pose",
    "approach_grasp_object",
    "grasp_target_object",
    "move_to_place_region",
    "place_target_object",
    "return_arm_home",
]


def create_pick_and_place_session(
    argv: list[str] | None = None,
    *,
    assume_grasp_path_clear: bool = True,
    assume_place_region_available: bool = True,
) -> tuple[GraphActionExecutor, ActionContext]:
    """创建可供操作图调用的执行端会话。

    输入：
        argv：与 run_mug_grasp.py 相同的命令行参数列表；
        assume_grasp_path_clear：当前是否默认认为抓取路径可通行；
        assume_place_region_available：当前是否默认认为放置区域可用。

    输出：
        executor：操作图动作执行器；
        context：一次任务共享上下文。
    """
    args = parse_args(argv)
    context = ActionContext(
        args=args,
        execution_config_builder=build_execution_config,
        metadata={
            "assume_grasp_path_clear": assume_grasp_path_clear,
            "assume_place_region_available": assume_place_region_available,
        },
    )
    executor = GraphActionExecutor(
        actions=build_default_pick_and_place_actions(),
        initial_conditions={
            Condition.SYSTEM_ONLINE,
            Condition.TASK_DISPATCHED,
        },
    )
    return executor, context


def query_graph_action(executor: GraphActionExecutor, action_name: str) -> ActionQueryResponse:
    """第一阶段：操作图询问动作前置条件是否满足。"""
    return executor.query_action(ActionQueryRequest(action_name=action_name))


def execute_graph_action(
    executor: GraphActionExecutor,
    context: ActionContext,
    action_name: str,
    *,
    subject: str | None = "left_arm",
    object_name: str | None = "target_object",
    target: str | None = "task_target",
    constraints: dict | None = None,
    payload: dict | None = None,
) -> ActionExecuteResponse:
    """第二阶段：操作图发送动作执行信号。"""
    return executor.execute_action(
        ActionExecuteRequest(
            action_name=action_name,
            execution_type="execute",
            subject=subject,
            object=object_name,
            target=target,
            constraints={} if constraints is None else dict(constraints),
            payload={} if payload is None else dict(payload),
        ),
        context,
    )


def call_graph_action(
    executor: GraphActionExecutor,
    context: ActionContext,
    action_name: str,
    *,
    subject: str | None = "left_arm",
    object_name: str | None = "target_object",
    target: str | None = "task_target",
    constraints: dict | None = None,
    payload: dict | None = None,
) -> tuple[ActionQueryResponse, ActionExecuteResponse | None]:
    """操作图调用单个动作的推荐入口。

    该函数严格执行两阶段协议：
    1. 先 query；
    2. 前置条件满足后再 execute。
    """
    query_response = query_graph_action(executor, action_name)
    if not query_response.can_execute:
        return query_response, None
    execute_response = execute_graph_action(
        executor,
        context,
        action_name,
        subject=subject,
        object_name=object_name,
        target=target,
        constraints=constraints,
        payload=payload,
    )
    return query_response, execute_response


def run_pick_and_place_graph(
    argv: list[str] | None = None,
    *,
    action_sequence: list[str] | None = None,
    verbose: bool = False,
) -> dict:
    """运行当前 Pick&Place 操作图主链。

    这是外部操作图最简单的批量调用入口；如果外部操作图需要自己做候选动作检索，
    应优先使用 create_pick_and_place_session() + call_graph_action()。
    """
    executor, context = create_pick_and_place_session(argv)
    sequence = DEFAULT_PICK_AND_PLACE_SEQUENCE if action_sequence is None else list(action_sequence)

    steps = []
    for action_name in sequence:
        query_response, execute_response = call_graph_action(executor, context, action_name)
        step = {
            "action_name": action_name,
            "query": query_response.to_dict(),
            "execute": None if execute_response is None else execute_response.to_dict(),
        }
        steps.append(step)
        if verbose:
            print(f"\n[query] {step['query']}")
            print(f"[execute] {step['execute']}")
        if execute_response is None or not execute_response.completed:
            break

    final_step = steps[-1] if steps else None
    completed = bool(final_step and final_step["execute"] and final_step["execute"]["completed"])
    return {
        "completed": completed,
        "steps": steps,
        "current_conditions": sorted(executor.conditions.as_strings()),
        "events": list(context.event_log),
        "trajectory_path": (
            str(context.execution_result.trajectory_path)
            if context.execution_result is not None and context.execution_result.trajectory_path
            else None
        ),
    }


def format_conditions(conditions) -> str:
    values = sorted(condition.value for condition in conditions)
    return "[" + ", ".join(values) + "]"


def print_result(title: str, result: ActionResult) -> None:
    print(f"\n[{title}]")
    print(f"action={result.action_name}")
    print(f"success={result.success}")
    print(f"emitted_conditions={format_conditions(result.emitted_conditions)}")
    if result.failed_reason:
        print(f"failed_reason={result.failed_reason}")
    if result.metrics:
        print(f"metrics={result.metrics}")


def print_condition_store(executor: GraphActionExecutor) -> None:
    print("\n[current_condition_store]")
    for condition in sorted(executor.conditions.as_strings()):
        print(f"- {condition}")


def print_pipeline_events(context: ActionContext) -> None:
    print("\n[pipeline_action_completed_events]")
    if not context.event_log:
        print("- <none>")
        return
    for index, event in enumerate(context.event_log, start=1):
        if event.get("event") != "action_completed":
            continue
        conditions = ", ".join(event.get("conditions", ()))
        print(f"{index}. action={event.get('action')} -> conditions=[{conditions}] metrics={event.get('metrics', {})}")


def query_then_execute(executor: GraphActionExecutor, context: ActionContext, action_name: str) -> ActionResult:
    query_response = query_graph_action(executor, action_name)
    print(f"\n[query] {query_response.to_dict()}")
    if not query_response.can_execute:
        return ActionResult(
            action_name=action_name,
            success=False,
            failed_reason="precondition_unmet: "
            + ",".join(condition.value for condition in query_response.missing_preconditions),
            metrics={"missing_conditions": [condition.value for condition in query_response.missing_preconditions]},
        )

    execute_response = execute_graph_action(executor, context, action_name)
    print(f"[execute] {execute_response.to_dict()}")
    return ActionResult(
        action_name=execute_response.action_name,
        success=execute_response.completed,
        emitted_conditions=set(execute_response.emitted_postconditions),
        failed_reason=execute_response.failed_reason,
        metrics=execute_response.metrics,
        events=list(execute_response.events),
    )


def main(argv: list[str] | None = None) -> int:
    executor, context = create_pick_and_place_session(argv)

    print_condition_store(executor)

    # 示例 1：前置条件不满足时，动作不会执行。
    result = query_then_execute(executor, context, "approach_grasp_object")
    print_result("precondition_check_example", result)

    # 示例 2：项目中尚未实现的动作会给出明确失败原因。
    result = query_then_execute(executor, context, "clear_obstacle")
    print_result("not_implemented_action_example", result)

    # 示例 3：外部操作图按顺序调用当前项目已支持的动作链。
    results = []
    for action_name in DEFAULT_PICK_AND_PLACE_SEQUENCE:
        result = query_then_execute(executor, context, action_name)
        results.append(result)
        if not result.success:
            break
    for result in results:
        print_result("graph_sequence", result)

    print_condition_store(executor)
    print_pipeline_events(context)

    final_result = results[-1] if results else result
    return 0 if final_result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())

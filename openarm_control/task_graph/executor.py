from __future__ import annotations

from collections.abc import Iterable

from openarm_control.task_graph.action_base import ActionContext, ActionResult, GraphAction
from openarm_control.task_graph.conditions import Condition, ConditionStore
from openarm_control.task_graph.protocol import (
    ActionExecuteRequest,
    ActionExecuteResponse,
    ActionQueryRequest,
    ActionQueryResponse,
)


class GraphActionExecutor:
    """操作图动作执行器。

    外部操作图可以按名称调用动作；执行器负责检查前置条件，并把动作返回的后置条件写入条件仓库。
    """

    def __init__(
        self,
        actions: Iterable[GraphAction] | None = None,
        initial_conditions: Iterable[Condition | str] | None = None,
    ):
        self.conditions = ConditionStore(initial_conditions)
        self._actions: dict[str, GraphAction] = {}
        if actions is not None:
            for action in actions:
                self.register(action)

    def register(self, action: GraphAction) -> None:
        if not action.name:
            raise ValueError("GraphAction.name must not be empty.")
        self._actions[action.name] = action

    def get_action(self, action_name: str) -> GraphAction:
        try:
            return self._actions[action_name]
        except KeyError as exc:
            raise KeyError(f"Unknown graph action: {action_name}") from exc

    def query_action(self, request: ActionQueryRequest) -> ActionQueryResponse:
        """第一阶段：操作图询问当前动作的前置条件是否满足。"""
        action = self.get_action(request.action_name)
        missing = action.preconditions.difference(self.conditions.snapshot())
        satisfied = action.preconditions.intersection(self.conditions.snapshot())
        current_conditions = tuple(sorted(self.conditions.snapshot(), key=lambda condition: condition.value))
        return ActionQueryResponse(
            action_name=action.name,
            query_type=request.query_type,
            can_execute=len(missing) == 0,
            satisfied_preconditions=tuple(sorted(satisfied, key=lambda condition: condition.value)),
            missing_preconditions=tuple(sorted(missing, key=lambda condition: condition.value)),
            current_conditions=current_conditions,
        )

    def execute_action(self, request: ActionExecuteRequest, context: ActionContext) -> ActionExecuteResponse:
        """第二阶段：操作图发送执行信号，执行端返回动作完成情况。"""
        query = self.query_action(
            ActionQueryRequest(
                action_name=request.action_name,
                query_type="precondition_check_before_execute",
            )
        )
        if not query.can_execute:
            return ActionExecuteResponse(
                action_name=request.action_name,
                execution_type=request.execution_type,
                completed=False,
                emitted_postconditions=tuple(),
                current_conditions=query.current_conditions,
                failed_reason="precondition_unmet: "
                + ",".join(condition.value for condition in query.missing_preconditions),
                metrics={"missing_conditions": [condition.value for condition in query.missing_preconditions]},
            )

        action = self.get_action(request.action_name)
        result = action.run(context, self.conditions)
        self.conditions.add_many(result.emitted_conditions)
        current_conditions = tuple(sorted(self.conditions.snapshot(), key=lambda condition: condition.value))
        return ActionExecuteResponse(
            action_name=result.action_name,
            execution_type=request.execution_type,
            completed=result.success,
            emitted_postconditions=tuple(sorted(result.emitted_conditions, key=lambda condition: condition.value)),
            current_conditions=current_conditions,
            failed_reason=result.failed_reason,
            metrics=result.metrics,
            events=tuple(result.events),
        )

    def run_action(self, action_name: str, context: ActionContext) -> ActionResult:
        response = self.execute_action(ActionExecuteRequest(action_name=action_name), context)
        return ActionResult(
            action_name=response.action_name,
            success=response.completed,
            emitted_conditions=set(response.emitted_postconditions),
            failed_reason=response.failed_reason,
            metrics=response.metrics,
            events=list(response.events),
        )

    def run_sequence(self, action_names: Iterable[str], context: ActionContext) -> list[ActionResult]:
        results = []
        for action_name in action_names:
            result = self.run_action(action_name, context)
            results.append(result)
            if not result.success:
                break
        return results

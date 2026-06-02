from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from openarm_control.task_graph.conditions import Condition, ConditionStore


@dataclass
class ActionContext:
    """操作图动作共享上下文。

    输入：
        args：命令行或外部任务参数；
        execution_config_builder：把 run_spec 和 generated_scene 转换为底层抓取配置的函数。

    输出：
        动作会逐步填充 run_spec、target_spec、generated_scene、config 和 execution_result。
    """

    args: Any | None = None
    execution_config_builder: Callable[[Any, Path], Any] | None = None
    run_spec: Any | None = None
    target_spec: Any | None = None
    generated_scene: Path | None = None
    config: Any | None = None
    execution_result: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    event_log: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ActionResult:
    """动作执行结果。

    success 表示动作自身是否完成；emitted_conditions 是动作完成后发送给操作图的后置条件。
    """

    action_name: str
    success: bool
    emitted_conditions: set[Condition] = field(default_factory=set)
    failed_reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)


class GraphAction:
    """操作图动作基类。"""

    name: str = ""
    preconditions: frozenset[Condition] = frozenset()
    postconditions: frozenset[Condition] = frozenset()

    def can_run(self, conditions: ConditionStore) -> bool:
        return conditions.has_all(self.preconditions)

    def precondition_failure(self, conditions: ConditionStore) -> ActionResult:
        missing = conditions.missing(self.preconditions)
        return ActionResult(
            action_name=self.name,
            success=False,
            emitted_conditions=set(),
            failed_reason="precondition_unmet: " + ",".join(sorted(condition.value for condition in missing)),
            metrics={"missing_conditions": sorted(condition.value for condition in missing)},
        )

    def run(self, context: ActionContext, conditions: ConditionStore) -> ActionResult:
        raise NotImplementedError


def result_success(
    action_name: str,
    emitted_conditions: Iterable[Condition],
    metrics: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
) -> ActionResult:
    return ActionResult(
        action_name=action_name,
        success=True,
        emitted_conditions=set(emitted_conditions),
        metrics={} if metrics is None else dict(metrics),
        events=[] if events is None else list(events),
    )


def result_failure(action_name: str, reason: str, metrics: dict[str, Any] | None = None) -> ActionResult:
    return ActionResult(
        action_name=action_name,
        success=False,
        failed_reason=reason,
        metrics={} if metrics is None else dict(metrics),
    )

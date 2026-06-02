from __future__ import annotations

"""操作图与执行端的两阶段通信协议。

阶段 1：操作图询问某动作当前是否可执行，执行端返回前置条件满足情况。
阶段 2：操作图发送执行信号，执行端执行动作并返回完成情况。
"""

from dataclasses import dataclass, field
from typing import Any

from openarm_control.task_graph.conditions import Condition


@dataclass(frozen=True)
class ActionQueryRequest:
    """操作图 -> 执行端：询问动作是否可执行。"""

    action_name: str
    query_type: str = "precondition_check"
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionQueryResponse:
    """执行端 -> 操作图：返回当前前置条件满足情况。"""

    action_name: str
    query_type: str
    can_execute: bool
    satisfied_preconditions: tuple[Condition, ...]
    missing_preconditions: tuple[Condition, ...]
    current_conditions: tuple[Condition, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_name": self.action_name,
            "query_type": self.query_type,
            "can_execute": self.can_execute,
            "satisfied_preconditions": [condition.value for condition in self.satisfied_preconditions],
            "missing_preconditions": [condition.value for condition in self.missing_preconditions],
            "current_conditions": [condition.value for condition in self.current_conditions],
        }


@dataclass(frozen=True)
class ActionExecuteRequest:
    """操作图 -> 执行端：发送动作执行信号。"""

    action_name: str
    execution_type: str = "execute"
    subject: str | None = None
    object: str | None = None
    target: str | None = None
    constraints: dict[str, Any] = field(default_factory=dict)
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActionExecuteResponse:
    """执行端 -> 操作图：返回动作执行完成情况。"""

    action_name: str
    execution_type: str
    completed: bool
    emitted_postconditions: tuple[Condition, ...]
    current_conditions: tuple[Condition, ...]
    failed_reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    events: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_name": self.action_name,
            "execution_type": self.execution_type,
            "completed": self.completed,
            "emitted_postconditions": [condition.value for condition in self.emitted_postconditions],
            "current_conditions": [condition.value for condition in self.current_conditions],
            "failed_reason": self.failed_reason,
            "metrics": dict(self.metrics),
            "events": list(self.events),
        }

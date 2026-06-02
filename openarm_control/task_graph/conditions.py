from __future__ import annotations

from enum import Enum
from typing import Iterable


class Condition(str, Enum):
    """操作图条件枚举。

    条件名称使用稳定字符串，方便外部操作图、日志和轨迹系统直接交换。
    """

    SYSTEM_ONLINE = "system_online"
    TASK_DISPATCHED = "task_dispatched"

    GRASP_POSE_READY = "grasp_pose_ready"
    PREGRASP_POSE_READY = "pregrasp_pose_ready"
    OBJECT_GRASPABLE = "object_graspable"
    GRASP_PATH_CLEAR = "grasp_path_clear"

    GRIPPER_EMPTY = "gripper_empty"
    GRIPPER_OPEN = "gripper_open"
    GRIPPER_CLOSED_OR_CONTACT_STABLE = "gripper_closed_or_contact_stable"

    REACHED_PREGRASP_POSE = "reached_pregrasp_pose"
    REACHED_GRASP_POSE = "reached_grasp_pose"

    OBJECT_HELD = "object_held"
    LIFT_COMPLETED = "lift_completed"

    REACHED_PREPLACE_POSE = "reached_preplace_pose"
    REACHED_PLACE_POSE = "reached_place_pose"
    PLACE_REGION_AVAILABLE = "place_region_available"
    OBJECT_PLACED = "object_placed"

    RELEASE_COMPLETED = "release_completed"
    ARM_RETURNED_HOME = "arm_returned_home"


def normalize_condition(condition: Condition | str) -> Condition:
    if isinstance(condition, Condition):
        return condition
    return Condition(str(condition))


class ConditionStore:
    """操作图运行时条件仓库。

    主要功能：
        1. 保存当前已经满足的条件；
        2. 判断动作前置条件是否全部满足；
        3. 接收动作完成后发出的后置条件。
    """

    def __init__(self, initial_conditions: Iterable[Condition | str] | None = None):
        self._conditions: set[Condition] = set()
        if initial_conditions is not None:
            self.add_many(initial_conditions)

    def add(self, condition: Condition | str) -> None:
        self._conditions.add(normalize_condition(condition))

    def add_many(self, conditions: Iterable[Condition | str]) -> None:
        for condition in conditions:
            self.add(condition)

    def has(self, condition: Condition | str) -> bool:
        return normalize_condition(condition) in self._conditions

    def has_all(self, conditions: Iterable[Condition | str]) -> bool:
        return all(self.has(condition) for condition in conditions)

    def missing(self, conditions: Iterable[Condition | str]) -> set[Condition]:
        return {normalize_condition(condition) for condition in conditions if not self.has(condition)}

    def snapshot(self) -> frozenset[Condition]:
        return frozenset(self._conditions)

    def as_strings(self) -> set[str]:
        return {condition.value for condition in self._conditions}

from __future__ import annotations

from enum import Enum


class GraspPhase(str, Enum):
    """抓取状态机阶段名。

    继承 str 是为了兼容已有轨迹记录和日志格式，外部看到的仍是原来的字符串。
    """

    PREGRASP_ALIGN = "pregrasp_align"
    GRIPPER_OPEN = "gripper_open"
    DESCENT_TO_GRASP = "descent_to_grasp"
    GRIPPER_CLOSE = "gripper_close"
    LIFT_AFTER_GRASP = "lift_after_grasp"
    BASE_SHIFT_TO_PLACE = "base_shift_to_place"
    PREPLACE_ALIGN = "preplace_align"
    DESCENT_TO_PLACE = "descent_to_place"
    GRIPPER_RELEASE = "gripper_release"
    POST_RELEASE_CLOSE = "post_release_close"
    POST_RELEASE_LIFT = "post_release_lift"
    BASE_SHIFT_TO_PICK = "base_shift_to_pick"
    RETURN_HOME = "return_home"


POSE_TRACKING_PHASES = {
    GraspPhase.PREGRASP_ALIGN.value,
    GraspPhase.DESCENT_TO_GRASP.value,
    GraspPhase.LIFT_AFTER_GRASP.value,
    GraspPhase.BASE_SHIFT_TO_PLACE.value,
    GraspPhase.PREPLACE_ALIGN.value,
    GraspPhase.DESCENT_TO_PLACE.value,
    GraspPhase.POST_RELEASE_LIFT.value,
    GraspPhase.BASE_SHIFT_TO_PICK.value,
}

GRIPPER_HOLD_PHASES = {
    GraspPhase.GRIPPER_OPEN.value,
    GraspPhase.GRIPPER_CLOSE.value,
    GraspPhase.GRIPPER_RELEASE.value,
    GraspPhase.POST_RELEASE_CLOSE.value,
    GraspPhase.RETURN_HOME.value,
}

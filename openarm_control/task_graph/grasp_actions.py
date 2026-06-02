from __future__ import annotations

from dataclasses import replace

from openarm_control.grasp.constraints import build_grasp_run_spec
from openarm_control.grasp.estimation import estimate_grasp_target
from openarm_control.grasp.execution import execute_grasp
from openarm_control.grasp.scene_targets import generate_target_scene
from openarm_control.task_graph.action_base import (
    ActionContext,
    ActionResult,
    GraphAction,
    result_failure,
    result_success,
)
from openarm_control.task_graph.conditions import Condition, ConditionStore, normalize_condition


class StartPickAndPlaceAction(GraphAction):
    name = "start_pick_and_place"
    preconditions = frozenset()
    postconditions = frozenset(
        {
            Condition.SYSTEM_ONLINE,
            Condition.TASK_DISPATCHED,
            Condition.GRIPPER_EMPTY,
        }
    )

    def run(self, context: ActionContext, conditions: ConditionStore) -> ActionResult:
        return result_success(self.name, self.postconditions)


class GenerateGraspPoseAction(GraphAction):
    name = "generate_grasp_pose"
    preconditions = frozenset({Condition.SYSTEM_ONLINE, Condition.TASK_DISPATCHED})
    postconditions = frozenset(
        {
            Condition.GRASP_POSE_READY,
            Condition.PREGRASP_POSE_READY,
            Condition.OBJECT_GRASPABLE,
        }
    )

    def run(self, context: ActionContext, conditions: ConditionStore) -> ActionResult:
        if context.args is None:
            return result_failure(self.name, "missing_action_context_args")
        if context.execution_config_builder is None:
            return result_failure(self.name, "missing_execution_config_builder")

        run_spec = context.metadata.get("prefetched_run_spec")
        target_spec = context.metadata.get("prefetched_target_spec")
        if run_spec is None or target_spec is None:
            run_spec = build_grasp_run_spec(context.args)
            target_spec = estimate_grasp_target(run_spec)
            run_spec = replace(
                run_spec,
                tcp_pose_in_object=target_spec.tcp_pose_in_object,
                pregrasp_pose_in_object=target_spec.pregrasp_pose_in_object,
            )
        generated_scene = generate_target_scene(run_spec, target_spec)
        config = context.execution_config_builder(run_spec, generated_scene)

        context.run_spec = run_spec
        context.target_spec = target_spec
        context.generated_scene = generated_scene
        context.config = config

        emitted = set(self.postconditions)
        if bool(context.metadata.get("assume_grasp_path_clear", True)):
            emitted.add(Condition.GRASP_PATH_CLEAR)
        if bool(context.metadata.get("assume_place_region_available", True)):
            emitted.add(Condition.PLACE_REGION_AVAILABLE)

        return result_success(
            self.name,
            emitted,
            metrics={
                "scene_path": str(generated_scene),
                "tcp_pose_path": str(run_spec.tcp_pose_path),
                "assume_grasp_path_clear": Condition.GRASP_PATH_CLEAR in emitted,
                "assume_place_region_available": Condition.PLACE_REGION_AVAILABLE in emitted,
            },
        )


class ExecutePickAndPlaceChainAction(GraphAction):
    """执行当前项目已经具备的完整 Pick&Place 主链。

    该动作内部调用现有抓取状态机，并在状态机阶段切换时接收后置条件事件。
    """

    name = "execute_pick_and_place_chain"
    preconditions = frozenset(
        {
            Condition.GRASP_POSE_READY,
            Condition.PREGRASP_POSE_READY,
            Condition.OBJECT_GRASPABLE,
            Condition.GRASP_PATH_CLEAR,
            Condition.GRIPPER_EMPTY,
            Condition.PLACE_REGION_AVAILABLE,
        }
    )
    postconditions = frozenset(
        {
            Condition.REACHED_PREGRASP_POSE,
            Condition.GRIPPER_OPEN,
            Condition.REACHED_GRASP_POSE,
            Condition.GRIPPER_CLOSED_OR_CONTACT_STABLE,
            Condition.OBJECT_HELD,
            Condition.LIFT_COMPLETED,
            Condition.REACHED_PREPLACE_POSE,
            Condition.REACHED_PLACE_POSE,
            Condition.OBJECT_PLACED,
            Condition.GRIPPER_EMPTY,
            Condition.RELEASE_COMPLETED,
        }
    )

    def run(self, context: ActionContext, conditions: ConditionStore) -> ActionResult:
        if context.config is None:
            return result_failure(self.name, "missing_grasp_execution_config")

        emitted_conditions: set[Condition] = set()
        events: list[dict] = []

        def on_pipeline_event(event: dict) -> None:
            copied_event = dict(event)
            events.append(copied_event)
            context.event_log.append(copied_event)
            if copied_event.get("event") != "action_completed":
                return
            event_conditions = set()
            for condition_value in copied_event.get("conditions", ()):
                try:
                    event_conditions.add(normalize_condition(condition_value))
                except ValueError:
                    continue
            emitted_conditions.update(event_conditions)
            conditions.add_many(event_conditions)

        result = execute_grasp(context.config, event_callback=on_pipeline_event)
        context.execution_result = result

        if result.converged:
            emitted_conditions.update(self.postconditions)
            return result_success(
                self.name,
                emitted_conditions,
                metrics={
                    "final_phase": result.final_phase,
                    "trajectory_path": str(result.trajectory_path) if result.trajectory_path else None,
                    "final_pos_err": result.final_pos_err,
                    "final_ori_err_deg": result.final_ori_err_deg,
                },
                events=events,
            )
        return ActionResult(
            action_name=self.name,
            success=False,
            emitted_conditions=emitted_conditions,
            failed_reason=f"pick_and_place_failed: final_phase={result.final_phase}",
            metrics={
                "final_phase": result.final_phase,
                "trajectory_path": str(result.trajectory_path) if result.trajectory_path else None,
                "final_pos_err": result.final_pos_err,
                "final_ori_err_deg": result.final_ori_err_deg,
            },
            events=events,
        )


class PipelineBackedAtomicAction(GraphAction):
    """由现有 pipeline 驱动的操作图原子动作。

    当前底层抓取执行仍是连续状态机。为了让外部操作图按原子动作调用，
    第一个需要真实运动的动作会触发 pipeline；后续动作从 pipeline 回传事件中确认自己的后置条件。
    """

    name: str = ""
    trigger_pipeline: bool = False

    def _run_pipeline_if_needed(self, context: ActionContext, conditions: ConditionStore) -> ActionResult | None:
        if context.execution_result is not None:
            return None
        if not self.trigger_pipeline:
            return result_failure(self.name, "pipeline_not_started")
        if context.config is None:
            return result_failure(self.name, "missing_grasp_execution_config")

        emitted_conditions: set[Condition] = set()
        events: list[dict] = []

        def on_pipeline_event(event: dict) -> None:
            copied_event = dict(event)
            events.append(copied_event)
            context.event_log.append(copied_event)
            if copied_event.get("event") != "action_completed":
                return
            event_conditions = set()
            for condition_value in copied_event.get("conditions", ()):
                try:
                    event_conditions.add(normalize_condition(condition_value))
                except ValueError:
                    continue
            emitted_conditions.update(event_conditions)
            conditions.add_many(event_conditions)

        result = execute_grasp(context.config, event_callback=on_pipeline_event)
        context.execution_result = result
        context.metadata["pipeline_events"] = events

        if not result.converged:
            return ActionResult(
                action_name=self.name,
                success=False,
                emitted_conditions=emitted_conditions,
                failed_reason=f"pick_and_place_failed: final_phase={result.final_phase}",
                metrics={
                    "final_phase": result.final_phase,
                    "trajectory_path": str(result.trajectory_path) if result.trajectory_path else None,
                    "final_pos_err": result.final_pos_err,
                    "final_ori_err_deg": result.final_ori_err_deg,
                },
                events=events,
            )
        return None

    def run(self, context: ActionContext, conditions: ConditionStore) -> ActionResult:
        if conditions.has_all(self.postconditions):
            return result_success(self.name, self.postconditions)

        pipeline_result = self._run_pipeline_if_needed(context, conditions)
        if pipeline_result is not None:
            return pipeline_result

        if not conditions.has_all(self.postconditions):
            missing = conditions.missing(self.postconditions)
            return ActionResult(
                action_name=self.name,
                success=False,
                emitted_conditions=set(),
                failed_reason="postcondition_unmet_after_pipeline: "
                + ",".join(sorted(condition.value for condition in missing)),
                metrics={"missing_postconditions": sorted(condition.value for condition in missing)},
            )

        metrics = {}
        if context.execution_result is not None:
            metrics = {
                "final_phase": context.execution_result.final_phase,
                "trajectory_path": str(context.execution_result.trajectory_path)
                if context.execution_result.trajectory_path
                else None,
                "final_pos_err": context.execution_result.final_pos_err,
                "final_ori_err_deg": context.execution_result.final_ori_err_deg,
            }
        return result_success(self.name, self.postconditions, metrics=metrics)


class ApproachGraspObjectAction(PipelineBackedAtomicAction):
    """靠近抓取对象：到达预抓取位姿并打开夹爪。"""

    name = "approach_grasp_object"
    trigger_pipeline = True
    preconditions = frozenset(
        {
            Condition.GRASP_POSE_READY,
            Condition.PREGRASP_POSE_READY,
            Condition.OBJECT_GRASPABLE,
            Condition.GRASP_PATH_CLEAR,
            Condition.GRIPPER_EMPTY,
        }
    )
    postconditions = frozenset({Condition.REACHED_PREGRASP_POSE, Condition.GRIPPER_OPEN})


class GraspTargetObjectAction(PipelineBackedAtomicAction):
    """抓取目标对象：到达抓取位姿，闭合夹爪并确认持有。"""

    name = "grasp_target_object"
    preconditions = frozenset(
        {
            Condition.REACHED_PREGRASP_POSE,
            Condition.GRIPPER_OPEN,
            Condition.OBJECT_GRASPABLE,
        }
    )
    postconditions = frozenset(
        {
            Condition.REACHED_GRASP_POSE,
            Condition.GRIPPER_CLOSED_OR_CONTACT_STABLE,
            Condition.OBJECT_HELD,
        }
    )


class MoveToPlaceRegionAction(PipelineBackedAtomicAction):
    """移动到放置位置：完成抬升并到达预放置位姿。"""

    name = "move_to_place_region"
    preconditions = frozenset(
        {
            Condition.OBJECT_HELD,
            Condition.PLACE_REGION_AVAILABLE,
        }
    )
    postconditions = frozenset({Condition.LIFT_COMPLETED, Condition.REACHED_PREPLACE_POSE})


class PlaceTargetObjectAction(PipelineBackedAtomicAction):
    """放置目标对象：下降到放置位姿并开爪释放。"""

    name = "place_target_object"
    preconditions = frozenset(
        {
            Condition.REACHED_PREPLACE_POSE,
            Condition.OBJECT_HELD,
            Condition.PLACE_REGION_AVAILABLE,
        }
    )
    postconditions = frozenset(
        {
            Condition.REACHED_PLACE_POSE,
            Condition.OBJECT_PLACED,
            Condition.GRIPPER_EMPTY,
            Condition.RELEASE_COMPLETED,
        }
    )


class ReturnArmHomeAction(PipelineBackedAtomicAction):
    """机械臂回位：确认底层 pipeline 已完成回位。"""

    name = "return_arm_home"
    preconditions = frozenset({Condition.OBJECT_PLACED, Condition.GRIPPER_EMPTY, Condition.RELEASE_COMPLETED})
    postconditions = frozenset({Condition.ARM_RETURNED_HOME})


class NotImplementedGraphAction(GraphAction):
    def __init__(
        self,
        name: str,
        preconditions: frozenset[Condition] | None = None,
        postconditions: frozenset[Condition] | None = None,
    ):
        self.name = name
        self.preconditions = frozenset() if preconditions is None else preconditions
        self.postconditions = frozenset() if postconditions is None else postconditions

    def run(self, context: ActionContext, conditions: ConditionStore) -> ActionResult:
        return result_failure(self.name, "action_not_implemented")


def build_default_pick_and_place_actions() -> list[GraphAction]:
    return [
        StartPickAndPlaceAction(),
        GenerateGraspPoseAction(),
        ApproachGraspObjectAction(),
        GraspTargetObjectAction(),
        MoveToPlaceRegionAction(),
        PlaceTargetObjectAction(),
        ReturnArmHomeAction(),
        ExecutePickAndPlaceChainAction(),
        NotImplementedGraphAction(
            name="clear_obstacle",
            preconditions=frozenset({Condition.SYSTEM_ONLINE, Condition.TASK_DISPATCHED}),
            postconditions=frozenset({Condition.GRASP_PATH_CLEAR}),
        ),
    ]

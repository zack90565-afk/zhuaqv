from __future__ import annotations

from concurrent import futures
from dataclasses import dataclass, field
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import grpc
import numpy as np

from openarm_control.grasp.constraints import build_grasp_run_spec, resolve_project_path
from openarm_control.grasp.estimation import apply_tcp_axis_mapping, build_pregrasp_pose
from openarm_control.grasp.execution import execute_grasp
from openarm_control.grasp.scene_targets import generate_target_scene
from openarm_control.grasp.types import GraspExecutionResult, GraspTargetSpec
from run_mug_grasp import build_execution_config


SERVICE_NAME = "execution.ExecutionService"
PRECHECK_METHOD = "/execution.ExecutionService/PrecheckAction"
START_EXECUTE_METHOD = "/execution.ExecutionService/StartExecuteAction"
QUERY_STATUS_METHOD = "/execution.ExecutionService/QueryActionStatus"
CHECKED_BY = "openarm_executor"
DEFAULT_M2T2_OUTPUT_DIR = Path("/home/tomli/Workspace/shared_task_data/task-pick-place-grpc-001/m2t2")
SELECTED_GRASP_POSE_FILENAME = "selected_grasp_pose.json"


ACTION_TO_WORLD_UPDATES = {
    "act_approach_target": {"at_grasp_pose": True},
    "act_grasp_target": {"target_grasped": True, "gripper_idle": False},
    "act_move_to_place": {"at_place_pose": True},
    "act_place_target": {"target_placed": True, "target_grasped": False, "gripper_idle": True},
    "act_return_home": {"robot_at_home": True, "task_closed": True},
}

ACTION_TO_POSTCONDITION = {
    "act_approach_target": "post_approach_target",
    "act_grasp_target": "post_grasp_target",
    "act_move_to_place": "post_move_to_place",
    "act_place_target": "post_place_target",
    "act_return_home": "post_return_home",
}

PIPELINE_EVENT_TO_ACTION = {
    "descend_to_grasp": "act_approach_target",
    "close_gripper": "act_grasp_target",
    "descend_to_place": "act_move_to_place",
    "release_gripper": "act_place_target",
    "return_arm_home": "act_return_home",
}

SUPPORTED_ACTIONS = frozenset(ACTION_TO_POSTCONDITION)
PIPELINE_BACKED_ACTIONS = {
    "act_approach_target",
    "act_grasp_target",
    "act_move_to_place",
    "act_place_target",
    "act_return_home",
}

LOG_LEVEL_PRIORITY = {
    "brief": 0,
    "detail": 1,
    "debug": 2,
}

ACTION_DISPLAY_NAMES = {
    "act_approach_target": "接近抓取目标",
    "act_grasp_target": "抓取目标对象",
    "act_move_to_place": "移动到放置位姿",
    "act_place_target": "释放放置目标",
    "act_return_home": "机械臂回位",
}

CONDITION_DISPLAY_NAMES = {
    "system_online": "系统在线",
    "task_received": "任务已接收",
    "gripper_idle": "夹爪空闲",
    "target_graspable": "目标可抓取",
    "grasp_unobstructed": "抓取路径无遮挡",
    "grasp_pose_ready": "抓取位姿已生成",
    "at_grasp_pose": "已到达抓取位姿",
    "target_grasped": "目标已夹持",
    "at_place_pose": "已到达放置位姿",
    "place_zone_available": "放置区域可用",
    "target_placed": "目标已放置",
    "robot_at_home": "机械臂已回位",
    "task_closed": "任务已闭环",
    "pipeline_started": "执行链已启动",
}

STATUS_DISPLAY_NAMES = {
    "precheck_reported": "前置条件已反馈",
    "accepted": "已受理",
    "running": "执行中",
    "completed": "已完成",
    "failed": "失败",
}

PHASE_DISPLAY_NAMES = {
    "pregrasp_align": "对齐预抓取位姿",
    "gripper_open": "打开夹爪",
    "descent_to_grasp": "下降到抓取位姿",
    "gripper_close": "闭合夹爪",
    "lift_after_grasp": "抓取后抬升",
    "preplace_align": "对齐预放置位姿",
    "descent_to_place": "下降到放置位姿",
    "gripper_release": "缓慢开爪释放",
    "return_home": "机械臂回位",
}


@dataclass
class ExecutionRecord:
    execution_id: str
    request: dict[str, Any]
    action_node_id: str
    status: str = "running"
    success: bool = True
    message: str = "动作正在执行"
    error_code: str = ""
    observed_postconditions: list[str] = field(default_factory=list)
    outputs: dict[str, Any] = field(default_factory=dict)


class PipelineActionGate:
    def __init__(self, server: "OpenArmExecutionService") -> None:
        self.server = server
        self._condition = threading.Condition()
        self._allowed_action: str | None = None

    def allow(self, action_node_id: str) -> None:
        with self._condition:
            self._allowed_action = action_node_id
            self._condition.notify_all()

    def wait_for_action(self, event: dict[str, Any]) -> None:
        action_node_id = PIPELINE_EVENT_TO_ACTION.get(str(event.get("action", "")))
        if action_node_id is None:
            return
        self.server._complete_pipeline_action(action_node_id, event)
        if action_node_id == "act_return_home":
            return
        with self._condition:
            if self._allowed_action == action_node_id:
                self._allowed_action = None
            while self.server.pipeline_failure is None and not self.server.pipeline_done and self._allowed_action is None:
                self._condition.wait(timeout=0.25)


class OpenArmExecutionService:
    def __init__(self, args: SimpleNamespace) -> None:
        self.args = args
        self.lock = threading.RLock()
        self.world_state = {
            "system_online": True,
            "task_received": True,
            "gripper_idle": True,
            "target_graspable": True,
            "grasp_unobstructed": True,
            "grasp_pose_ready": False,
            "at_grasp_pose": False,
            "target_grasped": False,
            "at_place_pose": False,
            "place_zone_available": True,
            "target_placed": False,
            "robot_at_home": False,
            "task_closed": False,
            "pipeline_started": False,
        }
        self.records: dict[str, ExecutionRecord] = {}
        self.active_execution_id: str | None = None
        self.pipeline_thread: threading.Thread | None = None
        self.pipeline_gate = PipelineActionGate(self)
        self.pipeline_done = False
        self.pipeline_failure: str | None = None
        self.pipeline_result: GraspExecutionResult | None = None
        self.config = None
        self.generated_scene: Path | None = None
        self.task_outputs: dict[str, Any] = {}
        self.selected_pose_path: Path | None = None
        self.selected_grasp_pose: dict[str, Any] | None = None
        self.m2t2_output_dir = _resolve_optional_path(
            getattr(args, "m2t2_output_dir", DEFAULT_M2T2_OUTPUT_DIR)
        )
        self.default_selected_pose_path = self.m2t2_output_dir / SELECTED_GRASP_POSE_FILENAME
        self.log_level = str(getattr(args, "log_level", "detail"))
        if self.log_level not in LOG_LEVEL_PRIORITY:
            self.log_level = "detail"
        self._last_query_log: dict[str, tuple[str, float]] = {}
        self._log(
            "执行端",
            f"M2T2 默认抓取位姿目录：{self.m2t2_output_dir}",
            level="brief",
        )

    def precheck_action(self, raw_request: bytes, context: grpc.ServicerContext) -> bytes:
        request = self._parse_request(raw_request)
        if request is None:
            return self._serialize_error("", "", "请求不是合法 JSON。", "INVALID_REQUEST")
        self._log_rpc_request("PrecheckAction", request)
        evaluated = self._evaluate_preconditions(request)
        evaluated.extend(self._evaluate_builtin_preconditions(request))
        failed = [item["condition_id"] for item in evaluated if not item["satisfied"]]
        self._log_precheck_result(request, evaluated, failed)
        response = self._response(
            request,
            status="precheck_reported",
            success=True,
            outputs={
                "all_gates_satisfied": len(failed) == 0,
                "failed_preconditions": failed,
            },
            evaluated_preconditions=evaluated,
            message="前置条件检查通过。" if not failed else "前置条件检查未通过。",
        )
        self._log_rpc_response("PrecheckAction", response)
        return _serialize(response)

    def start_execute_action(self, raw_request: bytes, context: grpc.ServicerContext) -> bytes:
        request = self._parse_request(raw_request)
        if request is None:
            return self._serialize_error("", "", "请求不是合法 JSON。", "INVALID_REQUEST")
        action_node_id = str(request.get("action_node_id", ""))
        self._log_rpc_request("StartExecuteAction", request)
        if action_node_id not in SUPPORTED_ACTIONS:
            response = self._response(
                request,
                status="failed",
                success=False,
                message=f"未知动作：{action_node_id}",
                error_code="UNKNOWN_ACTION",
            )
            self._log_rpc_response("StartExecuteAction", response)
            return _serialize(response)

        evaluated = self._evaluate_preconditions(request)
        evaluated.extend(self._evaluate_builtin_preconditions(request))
        failed = [item["condition_id"] for item in evaluated if not item["satisfied"]]
        if failed:
            self._log_precheck_result(request, evaluated, failed)
            response = self._response(
                request,
                status="failed",
                success=False,
                outputs={"failed_preconditions": failed},
                evaluated_preconditions=evaluated,
                message="前置条件不满足：" + ",".join(failed),
                error_code="PRECONDITION_UNMET",
            )
            self._log_rpc_response("StartExecuteAction", response)
            return _serialize(response)
        self._log_precheck_result(request, evaluated, failed)

        with self.lock:
            if self.active_execution_id is not None:
                response = self._response(
                    request,
                    status="failed",
                    success=False,
                    message="已有动作正在执行。",
                    error_code="EXECUTOR_BUSY",
                )
                self._log_rpc_response("StartExecuteAction", response)
                return _serialize(response)
            execution_id = "exec-" + uuid4().hex
            record = ExecutionRecord(
                execution_id=execution_id,
                request=dict(request),
                action_node_id=action_node_id,
                outputs={
                    "execution_id": execution_id,
                    **self._request_trace_outputs(request),
                },
            )
            self.records[execution_id] = record
            self.active_execution_id = execution_id
        self._log(
            "执行端",
            f"创建执行会话：动作={_action_label(action_node_id)}，execution_id={execution_id}",
            level="brief",
        )

        worker = threading.Thread(
            target=self._execute_action_worker,
            args=(execution_id,),
            name=f"openarm-action-{action_node_id}",
            daemon=True,
        )
        worker.start()
        self._log("执行端", "后台执行线程已启动，立即返回 accepted。", level="detail")
        response = self._response(
            request,
            status="accepted",
            success=True,
            outputs={"execution_id": execution_id},
            message="动作已受理。",
        )
        self._log_rpc_response("StartExecuteAction", response)
        return _serialize(response)

    def query_action_status(self, raw_request: bytes, context: grpc.ServicerContext) -> bytes:
        request = self._parse_request(raw_request)
        if request is None:
            return self._serialize_error("", "", "请求不是合法 JSON。", "INVALID_REQUEST")
        execution_id = str(request.get("parameters", {}).get("execution_id", ""))
        with self.lock:
            record = self.records.get(execution_id)
            if record is None:
                response = self._response(
                    request,
                    status="failed",
                    success=False,
                    message="没有找到对应的执行会话。",
                    error_code="EXECUTION_ID_NOT_FOUND",
                )
                self._log_rpc_request("QueryActionStatus", request)
                self._log_rpc_response("QueryActionStatus", response)
                return _serialize(response)
            response = self._response(
                request,
                status=record.status,
                success=record.success,
                outputs=dict(record.outputs),
                observed_postconditions=list(record.observed_postconditions),
                message=record.message,
                error_code=record.error_code,
            )
            self._log_query_status(record)
            if record.status in {"completed", "failed"} and self.active_execution_id == execution_id:
                self.active_execution_id = None
            return _serialize(response)

    def _execute_action_worker(self, execution_id: str) -> None:
        with self.lock:
            record = self.records[execution_id]
            action_node_id = record.action_node_id
        self._log("执行端", f"开始执行动作：{_action_label(action_node_id)}，execution_id={execution_id}", level="brief")
        try:
            if action_node_id == "act_approach_target":
                self._prepare_grasp_pose(record.request)
                self._ensure_pipeline_thread()
                self.pipeline_gate.allow(action_node_id)
                self._wait_for_pipeline_action(execution_id, action_node_id)
            elif action_node_id in PIPELINE_BACKED_ACTIONS:
                if self.config is None:
                    self._finish_record(
                        execution_id,
                        success=False,
                        message="尚未通过 act_approach_target 初始化抓取位姿。",
                        error_code="SESSION_NOT_READY",
                    )
                    return
                self._ensure_pipeline_thread()
                self.pipeline_gate.allow(action_node_id)
                self._wait_for_pipeline_action(execution_id, action_node_id)
            else:
                self._finish_record(
                    execution_id,
                    success=False,
                    message=f"不支持的动作：{action_node_id}",
                    error_code="UNKNOWN_ACTION",
                )
        except Exception as exc:
            self._log("执行端", f"动作线程异常：{_action_label(action_node_id)}，异常={exc}", level="brief")
            self._finish_record(
                execution_id,
                success=False,
                message=str(exc),
                error_code="PIPELINE_FAILED",
            )

    def _prepare_grasp_pose(self, request: dict[str, Any]) -> None:
        self._log("执行端", "根据 Gateway 注入的 M2T2 抓取位姿生成 MuJoCo 目标场景。", level="brief")
        run_spec = build_grasp_run_spec(self.args)
        selected_pose, selected_pose_path = self._resolve_selected_grasp_pose(request)
        tcp_pose = _selected_grasp_pose_to_transform(selected_pose)
        pregrasp_pose = build_pregrasp_pose(tcp_pose, run_spec.pregrasp_offset_m)
        target_spec = GraspTargetSpec(
            tcp_pose=tcp_pose,
            pregrasp_pose=pregrasp_pose,
            tcp_control_pose=apply_tcp_axis_mapping(tcp_pose, run_spec.tcp_axis_mapping),
            pregrasp_control_pose=apply_tcp_axis_mapping(pregrasp_pose, run_spec.tcp_axis_mapping),
        )
        generated_scene = generate_target_scene(run_spec, target_spec)
        config = build_execution_config(run_spec, generated_scene)
        self.generated_scene = Path(generated_scene)
        self.config = config
        self.selected_pose_path = selected_pose_path
        self.selected_grasp_pose = selected_pose
        self.task_outputs = self._request_trace_outputs(request)
        self.task_outputs["selected_grasp_pose"] = selected_pose
        if selected_pose.get("grasp_pose_id") is not None and "grasp_pose_id" not in self.task_outputs:
            self.task_outputs["grasp_pose_id"] = selected_pose["grasp_pose_id"]
        if selected_pose.get("id") is not None and "grasp_pose_id" not in self.task_outputs:
            self.task_outputs["grasp_pose_id"] = selected_pose["id"]
        if selected_pose_path is not None:
            self.task_outputs["selected_pose_path"] = str(selected_pose_path)
        self.world_state["grasp_pose_ready"] = True
        self._log(
            "执行端",
            f"抓取位姿准备完成：生成场景={self.generated_scene}，grasp_pose_id={self.task_outputs.get('grasp_pose_id', '-')}",
            level="brief",
        )

    def _ensure_pipeline_thread(self) -> None:
        if self.pipeline_thread is not None and self.pipeline_thread.is_alive():
            self._log("执行端", "仿真流水线已在运行，继续放行动作边界。", level="debug")
            return
        if self.pipeline_done:
            self._log("执行端", "仿真流水线已经结束，不再启动新线程。", level="debug")
            return
        self._log("执行端", "启动 MuJoCo 抓取放置仿真流水线线程。", level="brief")
        self.pipeline_thread = threading.Thread(
            target=self._run_pipeline_worker,
            name="openarm-pipeline-runtime",
            daemon=True,
        )
        self.pipeline_thread.start()

    def _run_pipeline_worker(self) -> None:
        try:
            self._log("仿真", "底层抓取放置流水线开始运行。", level="brief")
            self.pipeline_result = execute_grasp(
                self.config,
                event_callback=None,
                action_gate_callback=self.pipeline_gate.wait_for_action,
            )
            if not self.pipeline_result.converged:
                phase_text = _phase_label(self.pipeline_result.final_phase)
                self.pipeline_failure = f"抓取放置流程在阶段 {phase_text} 停止。"
                self._log("仿真", f"流水线失败：{self.pipeline_failure}", level="brief")
            else:
                self._log("仿真", "底层抓取放置流水线完成。", level="brief")
        except Exception as exc:
            self.pipeline_failure = str(exc)
            self._log("仿真", f"流水线异常退出：{exc}", level="brief")
        finally:
            self.pipeline_done = True
            with self.pipeline_gate._condition:
                self.pipeline_gate._condition.notify_all()

    def _wait_for_pipeline_action(self, execution_id: str, action_node_id: str) -> None:
        while True:
            with self.lock:
                record = self.records[execution_id]
                if record.status in {"completed", "failed"}:
                    return
            if self.pipeline_failure is not None:
                self._finish_record(
                    execution_id,
                    success=False,
                    message=self.pipeline_failure,
                    error_code="PIPELINE_FAILED",
                )
                return
            if self.pipeline_done and not self._world_action_complete(action_node_id):
                self._finish_record(
                    execution_id,
                    success=False,
                    message="底层流程结束，但当前动作尚未完成。",
                    error_code="PIPELINE_FAILED",
                )
                return
            time.sleep(0.1)

    def _complete_pipeline_action(self, action_node_id: str, event: dict[str, Any]) -> None:
        with self.lock:
            updates = ACTION_TO_WORLD_UPDATES.get(action_node_id, {})
            self.world_state.update(updates)
            for record in self.records.values():
                if record.action_node_id == action_node_id and record.status == "running":
                    record.status = "completed"
                    record.success = True
                    record.message = _action_completed_message(action_node_id)
                    record.observed_postconditions = [ACTION_TO_POSTCONDITION[action_node_id]]
                    record.outputs.update(self._pipeline_outputs())
                    self._log(
                        "执行端",
                        f"动作完成：{_action_label(action_node_id)}，后置条件={record.observed_postconditions[0]}",
                        level="brief",
                    )
                    self._log_pipeline_event(event)
                    self._log_world_state_updates(updates)
                    if self.active_execution_id == record.execution_id:
                        self.active_execution_id = None

    def _finish_record(
        self,
        execution_id: str,
        *,
        success: bool,
        message: str,
        error_code: str = "",
    ) -> None:
        with self.lock:
            record = self.records[execution_id]
            action_node_id = record.action_node_id
            record.status = "completed" if success else "failed"
            record.success = bool(success)
            record.message = message
            record.error_code = error_code
            if success:
                updates = ACTION_TO_WORLD_UPDATES.get(action_node_id, {})
                self.world_state.update(updates)
                record.observed_postconditions = [ACTION_TO_POSTCONDITION[action_node_id]]
                record.outputs.update(self._pipeline_outputs())
                self._log(
                    "执行端",
                    f"动作完成：{_action_label(action_node_id)}，后置条件={record.observed_postconditions[0]}",
                    level="brief",
                )
                self._log_world_state_updates(updates)
            else:
                self._log(
                    "执行端",
                    f"动作失败：{_action_label(action_node_id)}，原因：{message}，错误码：{error_code}",
                    level="brief",
                )
            if self.active_execution_id == execution_id:
                self.active_execution_id = None

    def _pipeline_outputs(self) -> dict[str, Any]:
        outputs: dict[str, Any] = dict(self.task_outputs)
        if self.generated_scene is not None:
            outputs["scene_path"] = str(self.generated_scene)
        if self.pipeline_result is not None:
            outputs.update(
                {
                    "final_phase": self.pipeline_result.final_phase,
                    "trajectory_path": str(self.pipeline_result.trajectory_path)
                    if self.pipeline_result.trajectory_path
                    else None,
                    "final_pos_err": self.pipeline_result.final_pos_err,
                    "final_ori_err_deg": self.pipeline_result.final_ori_err_deg,
                }
            )
        return outputs

    def _world_action_complete(self, action_node_id: str) -> bool:
        expected = ACTION_TO_WORLD_UPDATES.get(action_node_id, {})
        return all(self.world_state.get(key) == value for key, value in expected.items())

    def _evaluate_builtin_preconditions(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        action_node_id = str(request.get("action_node_id", ""))
        if action_node_id != "act_approach_target":
            return []

        selected_pose, selected_pose_path = self._resolve_selected_grasp_pose_quiet(request)
        pose_ready = selected_pose is not None or selected_pose_path is not None
        frame_value = _grasp_pose_frame(selected_pose)
        if frame_value is None and selected_pose_path is not None:
            file_pose = _load_selected_grasp_pose_file_quiet(selected_pose_path)
            frame_value = _grasp_pose_frame(file_pose)
        frame_world = bool(frame_value == "world")
        frame_condition_satisfied = bool((not pose_ready) or frame_world)
        with self.lock:
            gripper_idle = bool(self.world_state.get("gripper_idle", False))

        return [
            {
                "condition_id": "grasp_pose_ready",
                "description": "M2T2 抓取位姿已生成",
                "expression": {
                    "any": [
                        "parameters.selected_grasp_pose",
                        "parameters.selected_pose_path",
                        str(self.default_selected_pose_path),
                    ]
                },
                "graph_satisfied": False,
                "satisfied": bool(pose_ready),
                "checked_by": CHECKED_BY,
            },
            {
                "condition_id": "grasp_pose_frame_world",
                "description": "抓取位姿坐标系为 world",
                "expression": {"all": ["selected_grasp_pose.frame == world"]},
                "graph_satisfied": False,
                "satisfied": frame_condition_satisfied,
                "checked_by": CHECKED_BY,
            },
            {
                "condition_id": "gripper_idle",
                "description": "夹爪空闲",
                "expression": {"all": ["gripper_idle"]},
                "graph_satisfied": bool(gripper_idle),
                "satisfied": bool(gripper_idle),
                "checked_by": CHECKED_BY,
            },
        ]

    def _evaluate_preconditions(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        with self.lock:
            world_state = dict(self.world_state)
        evaluated = []
        preconditions = request.get("preconditions", [])
        if not isinstance(preconditions, list):
            return evaluated
        for item in preconditions:
            if not isinstance(item, dict):
                continue
            condition_id = str(item.get("condition_id", ""))
            expression = item.get("expression", {})
            if self._is_grasp_pose_ready_precondition(condition_id, expression):
                satisfied = self._has_selected_grasp_pose(request)
                if satisfied:
                    with self.lock:
                        self.world_state["grasp_pose_ready"] = True
                    world_state["grasp_pose_ready"] = True
            else:
                satisfied = self._evaluate_expression(expression, world_state)
            evaluated.append(
                {
                    "condition_id": condition_id,
                    "description": item.get("description", ""),
                    "expression": expression,
                    "graph_satisfied": bool(item.get("satisfied", False)),
                    "satisfied": bool(satisfied),
                    "checked_by": CHECKED_BY,
                }
            )
        return evaluated

    def _evaluate_expression(self, expression: Any, world_state: dict[str, Any]) -> bool:
        if not isinstance(expression, dict):
            return False
        if "all" in expression:
            return all(self._evaluate_term(item, world_state) for item in expression["all"])
        if "any" in expression:
            return any(self._evaluate_term(item, world_state) for item in expression["any"])
        if "not" in expression:
            return not self._evaluate_term(expression["not"], world_state)
        return False

    def _evaluate_term(self, term: Any, world_state: dict[str, Any]) -> bool:
        if isinstance(term, str):
            return bool(world_state.get(term, False))
        if isinstance(term, dict):
            return self._evaluate_expression(term, world_state)
        return False

    def _is_grasp_pose_ready_precondition(self, condition_id: str, expression: Any) -> bool:
        if condition_id == "pre_approach_target_grasp_pose_ready":
            return True
        return _expression_contains_term(expression, "grasp_pose_ready")

    def _has_selected_grasp_pose(self, request: dict[str, Any]) -> bool:
        selected_pose, selected_pose_path = self._resolve_selected_grasp_pose_quiet(request)
        return selected_pose is not None or selected_pose_path is not None

    def _resolve_selected_grasp_pose(self, request: dict[str, Any]) -> tuple[dict[str, Any], Path | None]:
        selected_pose, selected_pose_path = self._resolve_selected_grasp_pose_quiet(request)
        if selected_pose is None and selected_pose_path is None:
            raise ValueError(
                "act_approach_target 缺少 parameters.selected_grasp_pose、有效的 selected_pose_path，"
                f"且默认 M2T2 位姿文件不存在：{self.default_selected_pose_path}"
            )
        if selected_pose is None:
            selected_pose = _load_selected_grasp_pose_file(selected_pose_path)
        if _grasp_pose_frame(selected_pose) != "world":
            raise ValueError("selected_grasp_pose.frame 必须为 world。")
        return selected_pose, selected_pose_path

    def _resolve_selected_grasp_pose_quiet(self, request: dict[str, Any]) -> tuple[dict[str, Any] | None, Path | None]:
        parameters = request.get("parameters", {})
        if not isinstance(parameters, dict):
            return None, None
        selected_pose = parameters.get("selected_grasp_pose")
        if isinstance(selected_pose, dict):
            selected_pose = dict(selected_pose)
        else:
            selected_pose = None

        selected_pose_path = parameters.get("selected_pose_path")
        resolved_path = None
        if selected_pose_path:
            try:
                candidate = resolve_project_path(Path(str(selected_pose_path)))
                if candidate.is_file():
                    resolved_path = candidate
            except (OSError, ValueError):
                resolved_path = None
        if selected_pose is None and resolved_path is None and self.default_selected_pose_path.is_file():
            resolved_path = self.default_selected_pose_path
        return selected_pose, resolved_path

    def _request_trace_outputs(self, request: dict[str, Any]) -> dict[str, Any]:
        parameters = request.get("parameters", {})
        if not isinstance(parameters, dict):
            return {}
        outputs: dict[str, Any] = {}
        for key in ("task_instance_id", "shared_dir", "grasp_pose_id", "selected_pose_path"):
            if parameters.get(key) is not None:
                outputs[key] = parameters[key]
        return outputs

    def _log(self, section: str, message: str, *, level: str = "detail") -> None:
        if LOG_LEVEL_PRIORITY.get(self.log_level, 1) < LOG_LEVEL_PRIORITY.get(level, 1):
            return
        print(f"[{section}] {message}", flush=True)

    def _log_rpc_request(self, method_name: str, request: dict[str, Any]) -> None:
        action_node_id = str(request.get("action_node_id", ""))
        request_id = str(request.get("request_id", ""))
        self._log(
            "客户端交互",
            f"收到 {method_name}：动作={_action_label(action_node_id)}，request_id={request_id or '-'}",
            level="brief",
        )
        if method_name == "PrecheckAction":
            self._log_world_state_snapshot()

    def _log_rpc_response(self, method_name: str, response: dict[str, Any]) -> None:
        status = str(response.get("status", ""))
        success = bool(response.get("success", False))
        outputs = response.get("outputs", {})
        postconditions = response.get("observed_postconditions", [])
        suffix = ""
        if isinstance(outputs, dict) and outputs.get("execution_id"):
            suffix += f"，execution_id={outputs['execution_id']}"
        if postconditions:
            suffix += f"，后置条件={','.join(str(item) for item in postconditions)}"
        error_code = str(response.get("error_code", ""))
        if error_code:
            suffix += f"，错误码={error_code}"
        self._log(
            "客户端交互",
            f"返回 {method_name}：状态={_status_label(status)}({status})，success={success}{suffix}",
            level="detail",
        )

    def _log_precheck_result(
        self,
        request: dict[str, Any],
        evaluated: list[dict[str, Any]],
        failed: list[str],
    ) -> None:
        action_node_id = str(request.get("action_node_id", ""))
        if not evaluated:
            self._log("前置条件", f"{_action_label(action_node_id)}：无前置条件，允许执行。", level="detail")
            return
        if failed:
            self._log(
                "前置条件",
                f"{_action_label(action_node_id)}：未通过，失败条件数={len(failed)}。",
                level="brief",
            )
            for item in evaluated:
                if item["satisfied"]:
                    continue
                condition_id = str(item.get("condition_id", ""))
                description = str(item.get("description", ""))
                expression = item.get("expression", {})
                self._log(
                    "前置条件",
                    f"- {condition_id or '-'}：{description or '无描述'}，表达式={_format_expression(expression)}",
                    level="detail",
                )
            return
        self._log(
            "前置条件",
            f"{_action_label(action_node_id)}：全部通过，条件数={len(evaluated)}。",
            level="detail",
        )

    def _log_query_status(self, record: ExecutionRecord) -> None:
        now = time.time()
        last_status, last_time = self._last_query_log.get(record.execution_id, ("", 0.0))
        should_log = record.status != last_status or record.status != "running" or now - last_time >= 1.0
        if not should_log:
            return
        self._last_query_log[record.execution_id] = (record.status, now)
        postconditions = ",".join(record.observed_postconditions) if record.observed_postconditions else "-"
        self._log(
            "客户端交互",
            f"状态查询：execution_id={record.execution_id}，动作={_action_label(record.action_node_id)}，"
            f"状态={_status_label(record.status)}({record.status})，后置条件={postconditions}",
            level="detail",
        )

    def _log_world_state_updates(self, updates: dict[str, Any]) -> None:
        if not updates:
            return
        parts = [f"{key}={value}({CONDITION_DISPLAY_NAMES.get(key, key)})" for key, value in updates.items()]
        self._log("世界状态", "更新：" + "，".join(parts), level="detail")

    def _log_world_state_snapshot(self) -> None:
        with self.lock:
            true_items = [key for key, value in self.world_state.items() if bool(value)]
            false_items = [key for key, value in self.world_state.items() if not bool(value)]
        true_text = "，".join(f"{key}({CONDITION_DISPLAY_NAMES.get(key, key)})" for key in sorted(true_items))
        false_text = "，".join(f"{key}({CONDITION_DISPLAY_NAMES.get(key, key)})" for key in sorted(false_items))
        self._log("世界状态", f"当前为 True：{true_text or '-'}", level="debug")
        self._log("世界状态", f"当前为 False：{false_text or '-'}", level="debug")

    def _log_pipeline_event(self, event: dict[str, Any]) -> None:
        action = str(event.get("action", ""))
        conditions = event.get("conditions", ())
        metrics = event.get("metrics", {})
        condition_text = ",".join(str(item) for item in conditions) if conditions else "-"
        metric_text = _format_metrics(metrics if isinstance(metrics, dict) else {})
        self._log(
            "仿真事件",
            f"阶段动作={action}，产生条件={condition_text}，指标={metric_text or '-'}",
            level="detail",
        )

    def _parse_request(self, raw_request: bytes) -> dict[str, Any] | None:
        try:
            payload = json.loads(raw_request.decode("utf-8")) if raw_request else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        return payload

    def _response(
        self,
        request: dict[str, Any],
        *,
        status: str,
        success: bool,
        outputs: dict[str, Any] | None = None,
        evaluated_preconditions: list[dict[str, Any]] | None = None,
        observed_postconditions: list[str] | None = None,
        message: str = "",
        error_code: str = "",
    ) -> dict[str, Any]:
        return {
            "request_id": str(request.get("request_id", "")),
            "action_node_id": str(request.get("action_node_id", "")),
            "status": status,
            "success": bool(success),
            "outputs": {} if outputs is None else dict(outputs),
            "evaluated_preconditions": [] if evaluated_preconditions is None else list(evaluated_preconditions),
            "observed_postconditions": [] if observed_postconditions is None else list(observed_postconditions),
            "message": message,
            "error_code": error_code,
        }

    def _serialize_error(self, request_id: str, action_node_id: str, message: str, error_code: str) -> bytes:
        return _serialize(
            {
                "request_id": request_id,
                "action_node_id": action_node_id,
                "status": "failed",
                "success": False,
                "outputs": {},
                "evaluated_preconditions": [],
                "observed_postconditions": [],
                "message": message,
                "error_code": error_code,
            }
        )


def _serialize(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _resolve_optional_path(value: Any) -> Path:
    if value is None:
        return DEFAULT_M2T2_OUTPUT_DIR
    return resolve_project_path(Path(str(value)))


def _expression_contains_term(expression: Any, target_term: str) -> bool:
    if isinstance(expression, str):
        return target_term in expression
    if isinstance(expression, dict):
        return any(_expression_contains_term(value, target_term) for value in expression.values())
    if isinstance(expression, (list, tuple)):
        return any(_expression_contains_term(value, target_term) for value in expression)
    return False


def _load_selected_grasp_pose_file(path: Path | None) -> dict[str, Any]:
    if path is None:
        raise ValueError("selected_pose_path 为空。")
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取 selected_pose_path：{path}，原因：{exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"selected_pose_path 内容必须是 JSON object：{path}")
    if isinstance(payload.get("selected_grasp_pose"), dict):
        return dict(payload["selected_grasp_pose"])
    if isinstance(payload.get("grasp_pose"), dict):
        return dict(payload["grasp_pose"])
    return dict(payload)


def _load_selected_grasp_pose_file_quiet(path: Path | None) -> dict[str, Any] | None:
    try:
        return _load_selected_grasp_pose_file(path)
    except ValueError:
        return None


def _grasp_pose_frame(selected_pose: dict[str, Any] | None) -> str | None:
    if not isinstance(selected_pose, dict):
        return None
    frame = selected_pose.get("frame")
    return str(frame) if frame is not None else None


def _selected_grasp_pose_to_transform(selected_pose: dict[str, Any]) -> np.ndarray:
    position = np.asarray(selected_pose.get("position"), dtype=np.float32).reshape(3)
    quaternion = np.asarray(selected_pose.get("quaternion"), dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-8:
        raise ValueError("selected_grasp_pose.quaternion 不能为零四元数。")
    quaternion = quaternion / norm
    w, x, y, z = (float(value) for value in quaternion)
    rotation = np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = rotation
    transform[:3, 3] = position
    return transform


def _action_label(action_node_id: str) -> str:
    name = ACTION_DISPLAY_NAMES.get(action_node_id)
    return f"{name}({action_node_id})" if name else action_node_id or "-"


def _status_label(status: str) -> str:
    return STATUS_DISPLAY_NAMES.get(status, status or "-")


def _phase_label(phase_name: str) -> str:
    name = PHASE_DISPLAY_NAMES.get(phase_name)
    return f"{name}({phase_name})" if name else phase_name or "-"


def _format_expression(expression: Any) -> str:
    if isinstance(expression, dict):
        if "all" in expression:
            return "全部满足[" + ", ".join(_format_expression(item) for item in expression["all"]) + "]"
        if "any" in expression:
            return "任一满足[" + ", ".join(_format_expression(item) for item in expression["any"]) + "]"
        if "not" in expression:
            return "非(" + _format_expression(expression["not"]) + ")"
    if isinstance(expression, str):
        return f"{expression}({CONDITION_DISPLAY_NAMES.get(expression, expression)})"
    return str(expression)


def _format_metrics(metrics: dict[str, Any]) -> str:
    parts = []
    for key, value in metrics.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.5g}")
        else:
            parts.append(f"{key}={value}")
    return "，".join(parts)


def _action_completed_message(action_node_id: str) -> str:
    messages = {
        "act_approach_target": "机械臂已到达抓取位姿。",
        "act_grasp_target": "目标物体已被稳定夹持。",
        "act_move_to_place": "目标物体已移动到放置位姿。",
        "act_place_target": "目标物体已完成放置并释放。",
        "act_return_home": "机械臂已回到初始位，任务闭环完成。",
    }
    return messages.get(action_node_id, f"动作已完成：{action_node_id}")


def build_server(args: SimpleNamespace, host: str = "127.0.0.1", port: int = 50051) -> grpc.Server:
    service = OpenArmExecutionService(args=args)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    generic_handler = grpc.method_handlers_generic_handler(
        SERVICE_NAME,
        {
            "PrecheckAction": grpc.unary_unary_rpc_method_handler(
                service.precheck_action,
                request_deserializer=lambda raw: raw,
                response_serializer=lambda raw: raw,
            ),
            "StartExecuteAction": grpc.unary_unary_rpc_method_handler(
                service.start_execute_action,
                request_deserializer=lambda raw: raw,
                response_serializer=lambda raw: raw,
            ),
            "QueryActionStatus": grpc.unary_unary_rpc_method_handler(
                service.query_action_status,
                request_deserializer=lambda raw: raw,
                response_serializer=lambda raw: raw,
            ),
        },
    )
    server.add_generic_rpc_handlers((generic_handler,))
    server.add_insecure_port(f"{host}:{port}")
    return server

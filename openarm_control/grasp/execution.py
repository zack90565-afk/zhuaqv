from __future__ import annotations

from pathlib import Path

from openarm_control.config import PregraspMPPIConfig
from openarm_control.grasp.types import GraspExecutionResult


def execute_grasp(
    config: PregraspMPPIConfig,
    event_callback=None,
    action_gate_callback=None,
) -> GraspExecutionResult:
    """执行抓取流程。

    第一版重构保持原 pipeline 行为：真正的状态机仍在 pipeline 中，
    该函数提供新的执行层入口，后续逐步把状态机迁移到本模块。
    """
    from openarm_control.grasp.pipeline import run_pipeline

    result = run_pipeline(
        config=config,
        event_callback=event_callback,
        action_gate_callback=action_gate_callback,
    )
    if isinstance(result, GraspExecutionResult):
        return result
    return GraspExecutionResult(
        converged=bool(result.get("converged", False)),
        final_phase=str(result.get("final_phase", "")),
        trajectory_path=Path(result["trajectory_path"]) if result.get("trajectory_path") else None,
        final_pos_err=float(result.get("final_pos_err", float("inf"))),
        final_ori_err_deg=float(result.get("final_ori_err_deg", float("inf"))),
    )

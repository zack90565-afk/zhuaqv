"""CSV 日志回调工具。

输入:
- `GraspRunCSVLogger` 实例、阶段名和当前外环步号。

输出:
- 可直接传给内环控制器的日志回调函数。
"""

from __future__ import annotations


def build_inner_step_logger(run_logger, phase_name: str, outer_step: int):
    """构造 inner loop 日志回调。

    输入:
    - 外层运行日志器、当前阶段名和外环步号。

    输出:
    - 接收单步控制信息并写入 CSV 的回调函数。
    """

    def _logger(step_payload):
        run_logger.log_inner(
            sim_time=step_payload["sim_time"],
            outer_step=outer_step,
            inner_step=step_payload["inner_step"],
            phase=phase_name,
            q_ref=step_payload["q_ref"],
            dq_ref=step_payload["dq_ref"],
            q_actual=step_payload["q_actual"],
            dq_actual=step_payload["dq_actual"],
            q_err=step_payload["q_err"],
            dq_err=step_payload["dq_err"],
            tau_cmd=step_payload["tau_cmd"],
        )

    return _logger

from __future__ import annotations

from openarm_control.grasp.stages import GRIPPER_HOLD_PHASES


def format_viewer_mode(debug):
    """把控制器 debug 来源映射成人能看懂的 viewer 文本。"""
    selected_source = str(debug.get("selected_source", "initializing"))
    if selected_source == "guided_target_q_far_field":
        return "far_field_guided"
    if selected_source == "guided_target_q":
        return "guided_target_q"
    if selected_source == "mppi":
        return "mppi_refine"
    return selected_source


def format_phase_mode(phase_name: str, debug) -> str:
    """组合阶段名和控制模式，写入日志和 viewer overlay。"""
    if phase_name in GRIPPER_HOLD_PHASES:
        return f"{phase_name}:holding"
    return f"{phase_name}:{format_viewer_mode(debug)}"


def set_viewer_overlay(
    viewer_ctx,
    phase_name: str,
    mode_label: str,
    mppi_calls: int,
    pos_err: float | None = None,
    ori_err_deg: float | None = None,
) -> None:
    """刷新 MuJoCo viewer 左下角状态文本。"""
    if viewer_ctx is None:
        return
    import mujoco

    pos_err_text = "-" if pos_err is None else f"{pos_err:.4f} m"
    ori_err_text = "-" if ori_err_deg is None else f"{ori_err_deg:.2f} deg"
    viewer_ctx.set_texts(
        (
            mujoco.mjtFontScale.mjFONTSCALE_150,
            mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
            "Phase\nMode\nMPPI calls\nPos err\nOri err",
            f"{phase_name}\n{mode_label}\n{mppi_calls}\n{pos_err_text}\n{ori_err_text}",
        )
    )

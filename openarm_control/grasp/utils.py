from __future__ import annotations

import numpy as np

from openarm_control.config import PregraspMPPIConfig
from openarm_control.scene_utils import get_body_transform
from openarm_control.solvers.pose_solver import MPPIPoseSolver


def apply_local_target_offset(transform: np.ndarray, local_offset_xyz: tuple[float, float, float]) -> np.ndarray:
    """在目标姿态的局部坐标系下施加偏移，用于微调最终抓取目标。"""
    target_transform = np.asarray(transform, dtype=np.float32).copy()
    local_offset = np.asarray(local_offset_xyz, dtype=np.float32)
    target_transform[:3, 3] += target_transform[:3, :3] @ local_offset
    return target_transform


def build_cartesian_step_target(
    start_transform: np.ndarray,
    final_transform: np.ndarray,
    step_index: int,
    cartesian_step_m: float,
) -> tuple[np.ndarray, float]:
    """按固定笛卡尔步长从起点插值到终点，返回当前命令目标和进度。

    预抓取到抓取、抓取后抬升都用同一个逻辑：姿态保持终点姿态，
    位置按照直线段逐步逼近，避免一次性给控制器过大的位姿跳变。
    """
    start_transform = np.asarray(start_transform, dtype=np.float32)
    final_transform = np.asarray(final_transform, dtype=np.float32)
    start_pos = start_transform[:3, 3]
    final_pos = final_transform[:3, 3]
    delta = final_pos - start_pos
    total_distance = float(np.linalg.norm(delta))
    if total_distance <= 1e-8:
        return final_transform.copy(), 1.0
    commanded_distance = min(total_distance, max(1, int(step_index)) * float(cartesian_step_m))
    progress = commanded_distance / total_distance
    target_transform = final_transform.copy()
    target_transform[:3, 3] = start_pos + progress * delta
    return target_transform, progress


def make_body_attachment(solver: MPPIPoseSolver, body_name: str, tcp_transform: np.ndarray) -> dict:
    """创建物体-TCP 附着约束的运行时描述。

    这是演示用近似：夹紧稳定后记录物体相对 TCP 的位姿，
    后续每个仿真步把 freejoint 物体强制跟随 TCP。
    纯物理抓取时不要启用这个功能。
    """
    import mujoco

    body_id = mujoco.mj_name2id(solver.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"MuJoCo model is missing attach body '{body_name}'.")
    joint_start = int(solver.model.body_jntadr[body_id])
    joint_count = int(solver.model.body_jntnum[body_id])
    free_joint_id = -1
    for joint_id in range(joint_start, joint_start + joint_count):
        if solver.model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            free_joint_id = joint_id
            break
    if free_joint_id < 0:
        raise ValueError(f"Attach body '{body_name}' must have a freejoint.")
    body_transform = get_body_transform(solver.model, solver.data, body_name)
    return {
        "body_name": body_name,
        "qpos_adr": int(solver.model.jnt_qposadr[free_joint_id]),
        "dof_adr": int(solver.model.jnt_dofadr[free_joint_id]),
        "tcp_to_body": np.linalg.inv(np.asarray(tcp_transform, dtype=np.float64))
        @ np.asarray(body_transform, dtype=np.float64),
    }


def enforce_body_attachment(solver: MPPIPoseSolver, attachment: dict | None) -> None:
    """如果启用了附着近似，则在当前仿真步同步被抓物体位姿。"""
    if attachment is None:
        return
    import mujoco

    body_transform = np.asarray(solver.get_current_tcp_transform(), dtype=np.float64) @ attachment["tcp_to_body"]
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, body_transform[:3, :3].reshape(9))
    qpos_adr = int(attachment["qpos_adr"])
    dof_adr = int(attachment["dof_adr"])
    solver.data.qpos[qpos_adr : qpos_adr + 3] = body_transform[:3, 3]
    solver.data.qpos[qpos_adr + 3 : qpos_adr + 7] = quat
    solver.data.qvel[dof_adr : dof_adr + 6] = 0.0
    mujoco.mj_forward(solver.model, solver.data)


def build_body_transform(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """由位置和旋转矩阵构造 4x4 body 位姿。"""
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.asarray(rotation, dtype=np.float32).reshape(3, 3)
    transform[:3, 3] = np.asarray(position, dtype=np.float32).reshape(3)
    return transform


def build_place_tcp_targets(
    attachment: dict,
    reference_body_transform: np.ndarray,
    place_xy: tuple[float, float],
    preheight_m: float,
    release_clearance_m: float,
    orientation_reference_transform: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """根据物体参考位置/姿态和粘滞关系反算预放置/放置 TCP 位姿。

    reference_body_transform 提供放置高度；orientation_reference_transform
    提供放置姿态。后者为空时沿用 reference_body_transform 的姿态。

    输出顺序：
        preplace_tcp_transform, place_tcp_transform, preplace_body_transform, place_body_transform
    """
    reference_body_transform = np.asarray(reference_body_transform, dtype=np.float32)
    if orientation_reference_transform is None:
        orientation_reference_transform = reference_body_transform
    orientation_reference_transform = np.asarray(orientation_reference_transform, dtype=np.float32)
    place_position = reference_body_transform[:3, 3].copy()
    place_position[0] = float(place_xy[0])
    place_position[1] = float(place_xy[1])
    place_position[2] = float(reference_body_transform[2, 3]) + float(release_clearance_m)
    place_body_transform = build_body_transform(place_position, orientation_reference_transform[:3, :3])

    preplace_body_transform = place_body_transform.copy()
    preplace_body_transform[2, 3] += float(preheight_m)

    body_to_tcp = np.linalg.inv(np.asarray(attachment["tcp_to_body"], dtype=np.float64))
    preplace_tcp_transform = np.asarray(preplace_body_transform, dtype=np.float64) @ body_to_tcp
    place_tcp_transform = np.asarray(place_body_transform, dtype=np.float64) @ body_to_tcp
    return (
        preplace_tcp_transform.astype(np.float32),
        place_tcp_transform.astype(np.float32),
        preplace_body_transform.astype(np.float32),
        place_body_transform.astype(np.float32),
    )


def within_stage_tolerance(config: PregraspMPPIConfig, phase_name: str, pos_err: float, ori_err_deg: float) -> bool:
    """根据当前阶段选择对应的位姿收敛阈值。"""
    if phase_name == "descent_to_grasp":
        return bool(
            pos_err <= float(config.descent_pos_tolerance)
            and ori_err_deg <= float(config.descent_ori_tolerance_deg)
        )
    if phase_name in {"preplace_align", "descent_to_place"}:
        return bool(
            pos_err <= float(config.place_pos_tolerance)
            and ori_err_deg <= float(config.place_ori_tolerance_deg)
        )
    if phase_name in {"lift_after_grasp", "post_release_lift"}:
        return bool(
            pos_err <= float(config.lift_pos_tolerance)
            and ori_err_deg <= float(config.lift_ori_tolerance_deg)
        )
    return bool(
        pos_err <= float(config.pos_tolerance)
        and ori_err_deg <= float(config.ori_tolerance_deg)
    )


def pregrasp_plateau_ready(
    config: PregraspMPPIConfig,
    pos_delta: np.ndarray,
    pos_err: float,
    ori_err_deg: float,
    stable_delta: bool,
    mode_label: str,
) -> bool:
    """判断预抓取阶段是否已经进入可接受的平台区。

    MPPI 在局部可能很难严格满足目标阈值。这个判据允许在误差稳定、
    横向和高度误差都足够小的时候进入下一阶段，避免状态机卡死。
    """
    if mode_label.endswith("far_field_guided"):
        return False
    lateral_err = float(np.linalg.norm(np.asarray(pos_delta, dtype=np.float32)[:2]))
    vertical_err = float(abs(float(pos_delta[2])))
    plateau_pos_limit = max(float(config.pregrasp_plateau_min_pos_limit_m), float(config.pos_tolerance))
    plateau_lateral_limit = max(float(config.pregrasp_plateau_min_lateral_limit_m), float(config.pos_tolerance))
    plateau_vertical_limit = max(float(config.pregrasp_plateau_min_vertical_limit_m), float(config.pos_tolerance))
    return bool(
        stable_delta
        and pos_err <= plateau_pos_limit
        and lateral_err <= plateau_lateral_limit
        and vertical_err <= plateau_vertical_limit
        and ori_err_deg <= float(config.ori_tolerance_deg)
    )

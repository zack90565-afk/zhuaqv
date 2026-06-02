from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class GraspLiftSummary:
    """一次轨迹回放中的物体抬升摘要。"""

    trajectory_path: Path
    object_body_name: str
    tcp_body_name: str
    lift_mug_delta: np.ndarray
    lift_tcp_delta: np.ndarray
    total_mug_delta: np.ndarray
    final_hand_object_contacts: int
    final_table_contacts: int


def summarize_lift_from_trajectory(
    scene_path: Path,
    trajectory_path: Path,
    object_body_name: str = "mug",
    object_model_body_name: str = "mug_model",
    tcp_body_name: str = "openarm_left_hand_tcp",
    lift_phase_name: str = "lift_after_grasp",
) -> GraspLiftSummary:
    """从记录轨迹中统计抓取后抬升是否真正带动物体。

    这个函数只读取保存好的 npz，不重新跑仿真。它用于快速判断：
    - TCP 是否抬升；
    - 物体是否跟随抬升；
    - 最后一帧是否仍有手指-物体接触；
    - 物体是否仍与桌面接触。
    """
    import mujoco

    scene_path = Path(scene_path)
    trajectory_path = Path(trajectory_path)
    payload = np.load(trajectory_path, allow_pickle=True)
    phase = np.asarray(payload["phase_name"])
    qpos = np.asarray(payload["qpos"])
    qvel = np.asarray(payload["qvel"])
    lift_idx = np.flatnonzero(phase == lift_phase_name)
    if len(lift_idx) == 0:
        raise ValueError(f"Trajectory has no lift phase '{lift_phase_name}': {trajectory_path}")

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    object_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_body_name)
    tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tcp_body_name)
    if object_body_id < 0 or tcp_body_id < 0:
        raise ValueError("Scene is missing object or TCP body.")

    def body_positions(frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
        data.qpos[:] = qpos[frame_idx]
        data.qvel[:] = qvel[frame_idx]
        mujoco.mj_forward(model, data)
        return data.xpos[object_body_id].copy(), data.xpos[tcp_body_id].copy()

    initial_object_pos, _ = body_positions(0)
    lift_start_object_pos, lift_start_tcp_pos = body_positions(int(lift_idx[0]))
    final_object_pos, final_tcp_pos = body_positions(len(qpos) - 1)

    final_hand_object_contacts = 0
    final_table_contacts = 0
    for contact_idx in range(data.ncon):
        contact = data.contact[contact_idx]
        body1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[contact.geom1]) or ""
        body2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[contact.geom2]) or ""
        body_pair = {body1, body2}
        body_text = f"{body1} {body2}".lower()
        if "openarm_left" in body_text and "mug" in body_text:
            final_hand_object_contacts += 1
        if {"table", object_model_body_name} == body_pair:
            final_table_contacts += 1

    return GraspLiftSummary(
        trajectory_path=trajectory_path,
        object_body_name=object_body_name,
        tcp_body_name=tcp_body_name,
        lift_mug_delta=final_object_pos - lift_start_object_pos,
        lift_tcp_delta=final_tcp_pos - lift_start_tcp_pos,
        total_mug_delta=final_object_pos - initial_object_pos,
        final_hand_object_contacts=final_hand_object_contacts,
        final_table_contacts=final_table_contacts,
    )

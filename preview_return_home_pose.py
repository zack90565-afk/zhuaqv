from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from openarm_control.config import DEFAULT_PREGRASP_MPPI_CONFIG
from openarm_control.robot.openarm_constants import LEFT_JOINT_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview the post-place return-home pose in MuJoCo.")
    parser.add_argument(
        "--scene-path",
        type=Path,
        default=Path("scenes/generated/openarm_left_table_scene_tcp_targets.xml"),
        help="MuJoCo XML scene path.",
    )
    parser.add_argument(
        "--q2-lift-deg",
        type=float,
        default=float(np.degrees(DEFAULT_PREGRASP_MPPI_CONFIG.return_home_q2_lift_rad)),
        help="Joint-2 offset in degrees relative to the initial scene qpos. Defaults to config value.",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.scene_path.resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    q_indices = []
    q_mins = []
    q_maxs = []
    for joint_name in LEFT_JOINT_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"MuJoCo model is missing joint '{joint_name}'.")
        q_indices.append(int(model.jnt_qposadr[joint_id]))
        q_mins.append(float(model.jnt_range[joint_id, 0]))
        q_maxs.append(float(model.jnt_range[joint_id, 1]))

    q_home = data.qpos[q_indices].copy()
    q_target = q_home.copy()
    q_target[1] = np.clip(
        q_target[1] + np.radians(float(args.q2_lift_deg)),
        q_mins[1],
        q_maxs[1],
    )
    data.qpos[q_indices] = q_target
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    print(f"scene_path={args.scene_path.resolve()}")
    print(f"q2_lift_deg={float(args.q2_lift_deg):.3f}")
    print(f"q_home={np.array2string(q_home, precision=6, suppress_small=True)}")
    print(f"q_preview={np.array2string(q_target, precision=6, suppress_small=True)}")

    from mujoco import viewer as mj_viewer

    viewer_ctx = mj_viewer.launch_passive(model, data)
    try:
        while viewer_ctx.is_running():
            viewer_ctx.sync()
            time.sleep(0.01)
    finally:
        viewer_ctx.close()


if __name__ == "__main__":
    main()

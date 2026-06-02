"""MuJoCo 数据采样脚本。

输入:
- MuJoCo XML 模型路径、采样数量和输出 CSV 路径。
- 左臂关节范围内随机采样的关节角。

输出:
- 供 PINN 训练使用的关节到末端位姿数据集。
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pandas as pd

from openarm_control.config import DEFAULT_MUJOCO_GENERATE_DATA_CONFIG
from openarm_control.config import MujocoGenerateDataConfig


def rotmat_to_6d(matrix):
    """将 3x3 旋转矩阵转换为连续 6D 表示。"""

    x_col = matrix[:, 0]
    y_col = matrix[:, 1]
    return np.concatenate([x_col, y_col])


def generate_fast_left_arm_10k_csv(
    xml_path=None,
    num_samples=None,
    save_name=None,
    joint_step_deg=None,
    progress_interval=None,
    config: MujocoGenerateDataConfig | None = None,
):
    """批量采样左臂关节并导出训练数据。

    输入:
    - MuJoCo XML 路径、采样数量和输出 CSV 路径。
    - 或统一数据生成配置 `config`。

    输出:
    - 含关节角、末端位置和姿态 6D 表示的训练数据表。
    """

    config = DEFAULT_MUJOCO_GENERATE_DATA_CONFIG if config is None else config
    xml_path = str(config.xml_path if xml_path is None else xml_path)
    num_samples = int(config.num_samples if num_samples is None else num_samples)
    save_name = str(config.save_name if save_name is None else save_name)
    joint_step_deg = float(config.joint_step_deg if joint_step_deg is None else joint_step_deg)
    progress_interval = int(config.progress_interval if progress_interval is None else progress_interval)

    print(f"正在加载模型: {xml_path}")
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(mj_model)

    # 左臂输入为 7 个关节角。
    left_qpos_indices = [0, 1, 2, 3, 4, 5, 6]
    num_q = len(left_qpos_indices)

    left_joint_names = [f"openarm_left_joint{i}" for i in range(1, 8)]
    left_joint_ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in left_joint_names]

    # 按 5 度步长离散采样每个关节的候选角度。
    step_rad = math.radians(joint_step_deg)
    valid_angles_per_joint = []
    for jnt_id in left_joint_ids:
        q_min, q_max = mj_model.jnt_range[jnt_id]
        valid_angles_per_joint.append(np.arange(q_min, q_max, step_rad))

    # 输出 link1~7 与 tcp，其中 link1 仅保留旋转，其他刚体保留位置与旋转。
    left_body_names = [f"openarm_left_link{i}" for i in range(1, 8)] + ["openarm_left_hand_tcp"]
    target_body_ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name) for name in left_body_names]

    total_cols = num_q + 6 + (len(left_body_names) - 1) * 9
    data_matrix = np.zeros((num_samples, total_cols), dtype=np.float32)

    print(f"\n开始采样，共 {num_samples} 条数据，输出列数 {total_cols}。")

    for i in range(num_samples):
        q_target = np.zeros(mj_model.nq)
        rand_left_q = [np.random.choice(valid_angles_per_joint[j]) for j in range(num_q)]
        for idx, q_val in zip(left_qpos_indices, rand_left_q):
            q_target[idx] = q_val

        mj_data.qpos[:] = q_target
        mujoco.mj_forward(mj_model, mj_data)

        row_data = list(rand_left_q)
        for body_id, name in zip(target_body_ids, left_body_names):
            rotmat = mj_data.xmat[body_id].reshape(3, 3)
            rot6d = rotmat_to_6d(rotmat)

            if "link1" in name:
                row_data.extend(rot6d)
            else:
                pos = mj_data.xpos[body_id].copy()
                row_data.extend(pos)
                row_data.extend(rot6d)

        data_matrix[i] = row_data

        if progress_interval > 0 and (i + 1) % progress_interval == 0:
            print(f"已处理 {i + 1} / {num_samples} 条。")

    print("\n正在构建 DataFrame 并写入 CSV...")

    columns = [f"q_L{i+1}" for i in range(7)]
    for name in left_body_names:
        short_name = name.replace("openarm_", "").replace("left_", "L_")
        if "link1" in name:
            columns.extend(
                [
                    f"{short_name}_rx1",
                    f"{short_name}_rx2",
                    f"{short_name}_rx3",
                    f"{short_name}_ry1",
                    f"{short_name}_ry2",
                    f"{short_name}_ry3",
                ]
            )
        else:
            columns.extend(
                [
                    f"{short_name}_px",
                    f"{short_name}_py",
                    f"{short_name}_pz",
                    f"{short_name}_rx1",
                    f"{short_name}_rx2",
                    f"{short_name}_rx3",
                    f"{short_name}_ry1",
                    f"{short_name}_ry2",
                    f"{short_name}_ry3",
                ]
            )

    df = pd.DataFrame(data_matrix, columns=columns)
    df.to_csv(save_name, index=False, float_format="%.6f")
    print(f"数据生成完成，已保存到 {save_name}")


if __name__ == "__main__":
    generate_fast_left_arm_10k_csv(config=DEFAULT_MUJOCO_GENERATE_DATA_CONFIG)

"""场景与几何辅助工具。

输入:
- 场景 XML 路径、MuJoCo 模型与数据、PINN 预测器以及方块位姿。

输出:
- 方块稳定姿态、顶部悬停/侧向抓取目标位姿、障碍盒、TCP 位姿和调试接触信息。
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

from .controllers.mppi_pose_controller import build_box_obstacle_from_geom, rot6d_to_matrix


_WORLD_UP_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float32)


def compose_render_callbacks(*callbacks):
    """组合多个渲染回调。

    输入:
    - 若干可选的渲染或录制回调函数。

    输出:
    - 顺序调用这些回调的新回调函数。
    """

    valid_callbacks = [callback for callback in callbacks if callback is not None]
    if not valid_callbacks:
        return None

    def _render():
        for callback in valid_callbacks:
            callback()

    return _render


def build_viewer_marker_callback(
    viewer,
    model,
    data,
    cube_body_name: str = "grasp_cube",
    tcp_body_name: str = "openarm_left_hand_tcp",
    target_transform=None,
):
    """构造监视器标记回调，用于在 viewer 中显示关键空间点。

    输入:
    - `viewer`：`mujoco_viewer.MujocoViewer` 实例。
    - `model` / `data`：当前 MuJoCo 模型与数据。
    - `cube_body_name`：需要标记的方块刚体名称。
    - `tcp_body_name`：需要标记的 TCP 刚体名称。
    - `target_transform`：可选的目标抓取位姿；若提供则会额外标记目标点。

    输出:
    - 一个可在每帧渲染前调用的回调函数。
    """

    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cube_body_name)
    if cube_body_id < 0:
        raise ValueError(f"MuJoCo model is missing body '{cube_body_name}'.")
    tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tcp_body_name)
    if tcp_body_id < 0:
        raise ValueError(f"MuJoCo model is missing body '{tcp_body_name}'.")

    def _add_markers():
        cube_pos = np.asarray(data.xpos[cube_body_id], dtype=np.float32).copy()
        tcp_pos = np.asarray(data.xpos[tcp_body_id], dtype=np.float32).copy()
        target_pos = None
        if target_transform is not None:
            current_target_transform = target_transform() if callable(target_transform) else target_transform
            if current_target_transform is not None:
                target_pos = np.asarray(current_target_transform, dtype=np.float32).reshape(4, 4)[:3, 3].copy()
        viewer.add_marker(
            pos=cube_pos,
            size=np.array([0.012, 0.012, 0.012], dtype=np.float32),
            rgba=np.array([1.0, 0.15, 0.15, 0.95], dtype=np.float32),
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            label="",
        )
        viewer.add_marker(
            pos=tcp_pos,
            size=np.array([0.009, 0.009, 0.009], dtype=np.float32),
            rgba=np.array([0.15, 0.55, 1.0, 0.95], dtype=np.float32),
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            label="",
        )
        if target_pos is not None:
            viewer.add_marker(
                pos=target_pos,
                size=np.array([0.010, 0.010, 0.010], dtype=np.float32),
                rgba=np.array([0.15, 0.95, 0.25, 0.90], dtype=np.float32),
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                label="",
            )

    return _add_markers


def load_model_from_path(scene_path: Path, project_root: Path):
    """从场景路径加载 MuJoCo 模型。

    输入:
    - 场景 XML 路径和项目根目录。

    输出:
    - 成功加载的 `mujoco.MjModel`。
    """

    scene_path = Path(scene_path)
    project_root = Path(project_root)
    try:
        return mujoco.MjModel.from_xml_path(str(scene_path))
    except ValueError:
        os.chdir(project_root)
        try:
            relative_path = scene_path.resolve().relative_to(project_root)
        except ValueError:
            relative_path = scene_path
        return mujoco.MjModel.from_xml_path(str(relative_path))


def get_stable_cube_pose(scene_path: Path, project_root: Path, settle_steps: int = 400):
    """获取场景静置后的方块姿态。

    输入:
    - 场景 XML 路径、项目根目录和静置步数。

    输出:
    - 方块位置与旋转矩阵。
    """

    model = load_model_from_path(scene_path, project_root)
    data = mujoco.MjData(model)
    for _ in range(settle_steps):
        mujoco.mj_step(model, data)

    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "grasp_cube")
    return data.xpos[cube_id].copy(), data.xmat[cube_id].reshape(3, 3).copy()


def get_stable_grasp_target_pos(
    scene_path: Path,
    project_root: Path,
    geom_name: str = "grasp_cube_geom",
    settle_steps: int = 400,
):
    """获取场景静置后抓取目标几何体的中心位置。"""

    model = load_model_from_path(scene_path, project_root)
    data = mujoco.MjData(model)
    for _ in range(settle_steps):
        mujoco.mj_step(model, data)

    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if geom_id < 0:
        raise ValueError(f"MuJoCo model is missing geom '{geom_name}'.")
    return data.geom_xpos[geom_id].copy()


def build_hanging_target_transform(cube_pos, hover_height: float):
    """构造 TCP 在方块上方悬停的目标位姿。

    输入:
    - 方块中心位置和悬停高度。

    输出:
    - `(4, 4)` 齐次目标位姿矩阵。
    """

    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    transform[:3, 3] = np.array(
        [cube_pos[0], cube_pos[1], cube_pos[2] + hover_height],
        dtype=np.float32,
    )
    return transform


def build_vertical_descent_transforms(hover_target_transform, target_pos, z_step: float):
    """构造从高位目标到物体质心的 TCP 垂直下降位姿序列。"""

    hover_target_transform = np.asarray(hover_target_transform, dtype=np.float32).reshape(4, 4)
    target_pos = np.asarray(target_pos, dtype=np.float32).reshape(3)
    start_z = float(hover_target_transform[2, 3])
    end_z = float(target_pos[2])
    if start_z <= end_z + 1e-6:
        return []

    z_step = max(float(z_step), 1e-4)
    num_segments = max(1, int(np.ceil((start_z - end_z) / z_step)))
    z_values = np.linspace(start_z, end_z, num_segments + 1, dtype=np.float32)[1:]
    descent_transforms = []
    for z_value in z_values:
        transform = hover_target_transform.copy()
        transform[0, 3] = target_pos[0]
        transform[1, 3] = target_pos[1]
        transform[2, 3] = z_value
        descent_transforms.append(transform)
    return descent_transforms


def build_vertical_lift_transforms(start_transform, lift_delta_z: float, z_step: float):
    """构造从当前抓取位姿开始沿世界 z 轴垂直上抬的 TCP 位姿序列。"""

    start_transform = np.asarray(start_transform, dtype=np.float32).reshape(4, 4)
    start_pos = start_transform[:3, 3].copy()
    start_z = float(start_pos[2])
    end_z = start_z + max(float(lift_delta_z), 0.0)
    if end_z <= start_z + 1e-6:
        return []

    z_step = max(float(z_step), 1e-4)
    num_segments = max(1, int(np.ceil((end_z - start_z) / z_step)))
    z_values = np.linspace(start_z, end_z, num_segments + 1, dtype=np.float32)[1:]
    lift_transforms = []
    for z_value in z_values:
        transform = start_transform.copy()
        transform[2, 3] = z_value
        lift_transforms.append(transform)
    return lift_transforms


def _normalize_vector(vector, eps: float = 1e-8):
    """对三维向量做归一化。

    输入:
    - `vector`：待归一化的三维向量。
    - `eps`：防止除零的小量。

    输出:
    - 单位长度向量。
    """

    vector = np.asarray(vector, dtype=np.float32).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm <= eps:
        raise ValueError("Cannot normalize a near-zero vector.")
    return vector / norm


def _resolve_cube_axis(axis_name: str, cube_rotation, approach_direction):
    """把配置中的轴名称解析成世界系方向向量。

    输入:
    - `axis_name`：轴名称，可选 `auto`、`cube_x`、`cube_y`、`cube_z`、
      `world_x`、`world_y`、`world_z`，以及它们带 `-` 前缀的形式。
    - `cube_rotation`：方块当前旋转矩阵。
    - `approach_direction`：TCP 相对方块中心的接近方向。

    输出:
    - 可用于构造侧抓姿态的单位方向向量。
    """

    axis_name = str(axis_name).strip().lower()
    if axis_name == "auto":
        cube_x = cube_rotation[:, 0]
        cube_y = cube_rotation[:, 1]
        candidate = cube_x if abs(float(np.dot(cube_x, approach_direction))) < 0.7 else cube_y
        return _normalize_vector(candidate)

    sign = -1.0 if axis_name.startswith("-") else 1.0
    canonical_name = axis_name[1:] if axis_name.startswith("-") else axis_name
    axis_map = {
        "cube_x": np.asarray(cube_rotation[:, 0], dtype=np.float32),
        "cube_y": np.asarray(cube_rotation[:, 1], dtype=np.float32),
        "cube_z": np.asarray(cube_rotation[:, 2], dtype=np.float32),
        "world_x": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "world_y": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "world_z": np.array([0.0, 0.0, 1.0], dtype=np.float32),
        "x": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "y": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        "z": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }
    if canonical_name not in axis_map:
        raise ValueError(f"Unsupported axis name: {axis_name}")
    return _normalize_vector(sign * axis_map[canonical_name])


def _resolve_side_approach_direction(side_name: str, cube_rotation):
    """根据侧抓方向名称生成接近方向。

    输入:
    - `side_name`：侧抓方向名称，可选 `front`、`back`、`left`、`right`。
    - `cube_rotation`：方块当前旋转矩阵。

    输出:
    - 从方块中心指向 TCP 目标位置的单位方向向量。
    """

    side_name = str(side_name).strip().lower()
    side_map = {
        "front": -np.asarray(cube_rotation[:, 1], dtype=np.float32),
        "back": np.asarray(cube_rotation[:, 1], dtype=np.float32),
        "left": -np.asarray(cube_rotation[:, 0], dtype=np.float32),
        "right": np.asarray(cube_rotation[:, 0], dtype=np.float32),
    }
    if side_name not in side_map:
        raise ValueError(f"Unsupported grasp side: {side_name}")
    return _normalize_vector(side_map[side_name])


def build_side_grasp_target_transform(
    cube_pos,
    cube_rotation,
    side_name: str,
    standoff_distance: float,
    height_offset: float,
    lateral_offset: float = 0.0,
    closing_axis: str = "auto",
):
    """构造 TCP 朝向方块侧面的目标抓取位姿。

    输入:
    - `cube_pos`：方块中心在世界系中的位置。
    - `cube_rotation`：方块在世界系中的旋转矩阵。
    - `side_name`：侧抓方向，可选 `front`、`back`、`left`、`right`。
    - `standoff_distance`：TCP 相对方块中心沿接近方向的退让距离。
    - `height_offset`：目标点相对方块中心的竖直高度偏置。
    - `lateral_offset`：沿侧面切向的横向偏置。
    - `closing_axis`：夹爪开合方向对应的参考轴，默认 `auto`。

    输出:
    - `(4, 4)` 齐次目标位姿矩阵。
    """

    cube_pos = np.asarray(cube_pos, dtype=np.float32).reshape(3)
    cube_rotation = np.asarray(cube_rotation, dtype=np.float32).reshape(3, 3)
    approach_direction = _resolve_side_approach_direction(side_name, cube_rotation)
    closing_direction = _resolve_cube_axis(closing_axis, cube_rotation, approach_direction)

    # TCP 的局部 z 轴朝向与接近方向相反，使末端姿态朝向方块侧面。
    tcp_z_axis = -approach_direction
    closing_direction = closing_direction - np.dot(closing_direction, tcp_z_axis) * tcp_z_axis
    closing_direction = _normalize_vector(closing_direction)
    tcp_x_axis = _normalize_vector(np.cross(closing_direction, tcp_z_axis))
    tcp_y_axis = _normalize_vector(np.cross(tcp_z_axis, tcp_x_axis))

    lateral_direction = np.cross(_WORLD_UP_AXIS, approach_direction)
    lateral_norm = float(np.linalg.norm(lateral_direction))
    if lateral_norm <= 1e-8:
        lateral_direction = tcp_y_axis.copy()
    else:
        lateral_direction = lateral_direction / lateral_norm

    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = np.stack([tcp_x_axis, tcp_y_axis, tcp_z_axis], axis=1).astype(np.float32)
    transform[:3, 3] = (
        cube_pos
        + float(standoff_distance) * approach_direction
        + float(height_offset) * _WORLD_UP_AXIS
        + float(lateral_offset) * lateral_direction
    ).astype(np.float32)
    return transform


def get_cube_obstacle(model, data, clearance=0.05, weight=320.0):
    """从方块几何体生成障碍盒。

    输入:
    - MuJoCo 模型、数据、净空和权重。

    输出:
    - 用于碰撞惩罚的 `BoxObstacle`。
    """

    cube_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "grasp_cube_geom")
    if cube_geom_id < 0:
        raise ValueError("MuJoCo model is missing geom 'grasp_cube_geom'.")
    return build_box_obstacle_from_geom(
        model,
        data,
        cube_geom_id,
        clearance=clearance,
        weight=weight,
    )


def get_relevant_contacts(model, data):
    """筛选左臂相关接触对。

    输入:
    - MuJoCo 模型和数据。

    输出:
    - 适合调试展示的接触对与距离列表。
    """

    relevant = []
    for contact_id in range(int(data.ncon)):
        contact = data.contact[contact_id]
        geom1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or f"geom_{int(contact.geom1)}"
        geom2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or f"geom_{int(contact.geom2)}"
        pair = tuple(sorted((geom1, geom2)))
        left_involved = geom1.startswith("openarm_left_") or geom2.startswith("openarm_left_")
        obstacle_involved = (
            geom1.startswith("front_table_")
            or geom2.startswith("front_table_")
            or geom1.startswith("x_front_table_")
            or geom2.startswith("x_front_table_")
            or geom1.startswith("grasp_cube")
            or geom2.startswith("grasp_cube")
            or geom1.startswith("openarm_right_")
            or geom2.startswith("openarm_right_")
            or geom1.startswith("openarm_body_link0")
            or geom2.startswith("openarm_body_link0")
        )
        self_contact = geom1.startswith("openarm_left_") and geom2.startswith("openarm_left_")
        if left_involved and (obstacle_involved or self_contact):
            relevant.append((pair, float(contact.dist)))
    return relevant


def get_body_transform(model, data, body_name: str):
    """读取指定刚体的世界位姿。

    输入:
    - MuJoCo 模型、数据和刚体名称。

    输出:
    - `(4, 4)` 齐次位姿矩阵。
    """

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"MuJoCo model is missing body '{body_name}'.")
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = data.xmat[body_id].reshape(3, 3)
    transform[:3, 3] = data.xpos[body_id]
    return transform


def predict_tcp_transform_from_q(predictor, q_target):
    """根据目标关节预测 TCP 位姿。

    输入:
    - 位姿预测器和目标关节数组。

    输出:
    - `(4, 4)` TCP 齐次位姿矩阵。
    """

    pose_batch = predictor.predict(np.asarray(q_target, dtype=np.float32)[None, :])
    tcp_pos, tcp_rot6d = predictor.extract_tcp_pose(pose_batch)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = rot6d_to_matrix(tcp_rot6d)[0].astype(np.float32)
    transform[:3, 3] = tcp_pos[0].astype(np.float32)
    return transform

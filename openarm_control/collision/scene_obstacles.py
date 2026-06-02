from __future__ import annotations

import mujoco
import numpy as np

from openarm_control.config import CollisionTuning, DEFAULT_COLLISION_TUNING
from openarm_control.collision.types import BoxObstacle
from openarm_control.robot.openarm_constants import RIGHT_OBSTACLE_BODIES, SCENE_OBJECT_COLLISION_BODIES

# ============================================================================
# MuJoCo 场景障碍物提取模块
#
# 主要功能：
#   1. 从 MuJoCo 模型中提取桌面/平台盒障碍物；
#   2. 收集右臂、底座、抓取物等静态障碍点；
#   3. 估计左臂链节和 TCP 附近夹爪几何的碰撞半径。
#
# 主要输入：
#   model       # mujoco.MjModel，仿真模型
#   data        # mujoco.MjData，仿真状态
#   body_names  # tuple[str] / list[str]，待提取 body 名称
#   geom_names  # list[str]，待提取 geom 名称
#
# 主要输出：
#   boxes       # list[BoxObstacle]，盒障碍物
#   points      # np.ndarray(N, 3)，静态障碍点
#   radii       # np.ndarray(N,)，静态障碍半径
#   offsets     # np.ndarray(K, 3)，TCP 坐标系下附着几何偏移
#
# 调用示例：
#   table_obstacles = extract_scene_box_obstacles(model, data)
#   static_points, static_radii = collect_static_robot_obstacles(model, data)
# ============================================================================


def _collision_tuning(tuning: CollisionTuning | None = None) -> CollisionTuning:
    return DEFAULT_COLLISION_TUNING if tuning is None else tuning


def collect_body_collision_radii(model, body_names, scale=None, min_radius=None, max_radius=None, tuning: CollisionTuning | None = None):
    tuning = _collision_tuning(tuning)
    scale = tuning.body_radius_scale if scale is None else scale
    min_radius = tuning.min_body_radius if min_radius is None else min_radius
    max_radius = tuning.max_body_radius if max_radius is None else max_radius
    radii = []
    for body_name in body_names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            radii.append(min_radius)
            continue
        geom_adr = int(model.body_geomadr[body_id])
        geom_num = int(model.body_geomnum[body_id])
        body_radius = 0.0
        for geom_id in range(geom_adr, geom_adr + geom_num):
            geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if not geom_name.endswith("_collision") and int(model.geom_group[geom_id]) != 3:
                continue
            body_radius = max(body_radius, float(model.geom_rbound[geom_id]))
        if body_radius <= 1e-6:
            body_radius = min_radius / max(scale, 1e-6)
        radii.append(float(np.clip(scale * body_radius, min_radius, max_radius)))
    return np.asarray(radii, dtype=np.float32)


def collect_geom_collision_radii(model, geom_names, scale=None, min_radius=None, max_radius=None, tuning: CollisionTuning | None = None):
    tuning = _collision_tuning(tuning)
    scale = tuning.body_radius_scale if scale is None else scale
    min_radius = tuning.min_body_radius if min_radius is None else min_radius
    max_radius = tuning.max_body_radius if max_radius is None else max_radius
    radii = []
    for geom_name in geom_names:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if geom_id < 0:
            radii.append(min_radius)
            continue
        radii.append(float(np.clip(scale * model.geom_rbound[geom_id], min_radius, max_radius)))
    return np.asarray(radii, dtype=np.float32)


def collect_tcp_attached_collision_samples(
    model,
    data,
    tcp_body_name,
    geom_names,
    scale=None,
    min_radius=None,
    max_radius=None,
    tuning: CollisionTuning | None = None,
):
    """采样随 TCP 运动的夹爪碰撞近似点。

    输入：
        model/data：MuJoCo 模型和状态；
        tcp_body_name：TCP body 名称；
        geom_names：手掌和手指 collision geom 名称。

    输出：
        offsets：shape=(K, 3)，采样点在 TCP 坐标系下的位置；
        radii：shape=(K,)，每个采样点的小球半径。

    说明：
        只用 geom 中心点会漏掉手指边角，MPPI 可能认为轨迹安全而真实 mesh 已经碰桌。
        这里对每个 geom 采样中心点和本地 xyz 正负端点，用更小半径的多球覆盖夹爪。
    """
    tuning = _collision_tuning(tuning)
    scale = tuning.body_radius_scale if scale is None else scale
    min_radius = tuning.min_body_radius if min_radius is None else min_radius
    max_radius = tuning.max_body_radius if max_radius is None else max_radius
    tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tcp_body_name)
    if tcp_body_id < 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    tcp_pos = data.xpos[tcp_body_id].copy()
    tcp_rot = data.xmat[tcp_body_id].reshape(3, 3).copy()
    offsets = []
    radii = []
    for geom_name in geom_names:
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if geom_id < 0:
            continue
        geom_pos = data.geom_xpos[geom_id].copy()
        geom_rot = data.geom_xmat[geom_id].reshape(3, 3).copy()
        geom_size = np.asarray(model.geom_size[geom_id], dtype=np.float64).reshape(-1)
        if geom_size.size >= 3:
            half_extents = geom_size[:3]
            radius = float(np.clip(float(tuning.tcp_box_radius_scale) * float(np.min(half_extents)), min_radius, max_radius))
            sample_points = [geom_pos]
            for axis_idx in range(3):
                extent = float(half_extents[axis_idx])
                if extent <= 1e-6:
                    continue
                axis = geom_rot[:, axis_idx]
                sample_points.append(geom_pos + axis * extent)
                sample_points.append(geom_pos - axis * extent)
        else:
            radius = float(np.clip(scale * model.geom_rbound[geom_id], min_radius, max_radius))
            sample_points = [geom_pos]
        for sample_point in sample_points:
            offsets.append((tcp_rot.T @ (sample_point - tcp_pos)).astype(np.float32))
            radii.append(radius)
    if not offsets:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.asarray(offsets, dtype=np.float32), np.asarray(radii, dtype=np.float32)


def collect_tcp_attached_collision_offsets(model, data, tcp_body_name, geom_names):
    offsets, _ = collect_tcp_attached_collision_samples(model, data, tcp_body_name, geom_names)
    return offsets


def build_box_obstacle_from_geom(model, data, geom_id, clearance=None, weight=None, tuning: CollisionTuning | None = None):
    tuning = _collision_tuning(tuning)
    clearance = tuning.platform_clearance_m if clearance is None else clearance
    weight = tuning.platform_weight if weight is None else weight
    geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or f"geom_{geom_id}"
    center = data.geom_xpos[geom_id].copy()
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    half_sizes = model.geom_size[geom_id].copy()
    world_half_extents = np.abs(rotation) @ half_sizes
    return BoxObstacle(
        name=geom_name,
        low=center - world_half_extents,
        high=center + world_half_extents,
        clearance=float(clearance),
        weight=float(weight),
    )


def extract_scene_box_obstacles(model, data, tuning: CollisionTuning | None = None):
    tuning = _collision_tuning(tuning)
    boxes = []
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom_id]) or ""
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        if geom_name.startswith("robot_platform_"):
            boxes.append(build_box_obstacle_from_geom(model, data, geom_id, tuning=tuning))
        elif body_name == "table" or geom_name.startswith("table_"):
            boxes.append(
                build_box_obstacle_from_geom(
                    model,
                    data,
                    geom_id,
                    clearance=tuning.table_clearance_m,
                    weight=tuning.table_weight,
                    tuning=tuning,
                )
            )
    return boxes


def collect_static_robot_obstacles(model, data, tuning: CollisionTuning | None = None):
    tuning = _collision_tuning(tuning)
    points = []
    radii = []
    for body_name in RIGHT_OBSTACLE_BODIES:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            continue
        geom_adr = int(model.body_geomadr[body_id])
        geom_num = int(model.body_geomnum[body_id])
        added = False
        for geom_id in range(geom_adr, geom_adr + geom_num):
            geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            if not geom_name.endswith("_collision") and int(model.geom_group[geom_id]) != 3:
                continue
            points.append(data.geom_xpos[geom_id].copy())
            radii.append(
                float(
                    np.clip(
                        float(tuning.body_radius_scale) * model.geom_rbound[geom_id],
                        float(tuning.min_body_radius),
                        float(tuning.max_body_radius),
                    )
                )
            )
            added = True
        if not added:
            points.append(data.xpos[body_id].copy())
            radii.append(
                float(tuning.static_body_link0_radius)
                if "body_link0" in body_name
                else float(tuning.static_body_default_radius)
            )
    return np.asarray(points, dtype=np.float32), np.asarray(radii, dtype=np.float32)


def collect_scene_object_obstacles(model, data, body_names=SCENE_OBJECT_COLLISION_BODIES, tuning: CollisionTuning | None = None):
    tuning = _collision_tuning(tuning)
    points = []
    radii = []
    for body_name in body_names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            continue
        geom_adr = int(model.body_geomadr[body_id])
        geom_num = int(model.body_geomnum[body_id])
        for geom_id in range(geom_adr, geom_adr + geom_num):
            if int(model.geom_group[geom_id]) != 3:
                continue
            points.append(data.geom_xpos[geom_id].copy())
            radii.append(
                float(
                    np.clip(
                        float(tuning.body_radius_scale) * model.geom_rbound[geom_id],
                        float(tuning.scene_object_min_radius),
                        float(tuning.scene_object_max_radius),
                    )
                )
            )
    if not points:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.asarray(points, dtype=np.float32), np.asarray(radii, dtype=np.float32)


def collect_ramekin_obstacles(model, data):
    return collect_scene_object_obstacles(model, data)

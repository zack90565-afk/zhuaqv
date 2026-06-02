from __future__ import annotations

import numpy as np

from openarm_control.collision.constants import COLLISION_POINT_SAMPLES_PER_SEGMENT
from openarm_control.collision.types import BoxObstacle

# ============================================================================
# 碰撞几何工具模块
#
# 主要功能：
#   1. 计算点到 AABB 盒障碍物的距离；
#   2. 将稀疏机械臂链节点插值成密集碰撞采样点；
#   3. 根据软/硬安全距离生成分段碰撞惩罚。
#
# 主要输入：
#   points        # np.ndarray(..., 3)，待检测点
#   box           # BoxObstacle，轴对齐盒障碍物
#   chain_points  # np.ndarray(N, L, 3)，机械臂链节点
#   chain_radii   # np.ndarray(L,)，链节点等效碰撞半径
#
# 主要输出：
#   distances     # np.ndarray(...,)，点到盒子的距离
#   dense_points  # np.ndarray(N, K, 3)，插值后的密集碰撞点
#   dense_radii   # np.ndarray(K,)，密集碰撞点半径
#   penalty       # np.ndarray，碰撞惩罚
#
# 调用示例：
#   dense_points, dense_radii = build_dense_collision_points(chain_points, chain_radii)
# ============================================================================


def point_aabb_distance(points, box: BoxObstacle):
    clamped = np.clip(points, box.low, box.high)
    return np.linalg.norm(points - clamped, axis=-1)


def compute_piecewise_penalty(distances, soft_clearance, hard_clearance, soft_weight, hard_weight):
    soft_clearance = np.asarray(soft_clearance, dtype=np.float32)
    hard_clearance = np.asarray(hard_clearance, dtype=np.float32)
    soft_penetration = np.maximum(0.0, soft_clearance - distances)
    hard_penetration = np.maximum(0.0, hard_clearance - distances)
    return float(soft_weight) * (soft_penetration**2) + float(hard_weight) * (hard_penetration**2)


def append_root_to_link_points(link_points, root_pos):
    root = np.broadcast_to(np.asarray(root_pos, dtype=np.float32), (link_points.shape[0], 1, 3))
    return np.concatenate([root, link_points], axis=1)


def build_dense_collision_points(chain_points, chain_radii, samples_per_segment=COLLISION_POINT_SAMPLES_PER_SEGMENT):
    alphas = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False, dtype=np.float32)
    segment_start = chain_points[:, :-1, None, :]
    segment_end = chain_points[:, 1:, None, :]
    dense_points = segment_start * (1.0 - alphas[None, None, :, None]) + segment_end * alphas[None, None, :, None]
    dense_points = dense_points.reshape(chain_points.shape[0], -1, 3)
    dense_points = np.concatenate([dense_points, chain_points[:, -1:, :]], axis=1)
    segment_radii = np.maximum(chain_radii[:-1], chain_radii[1:])
    dense_radii = np.repeat(segment_radii, samples_per_segment).astype(np.float32)
    dense_radii = np.concatenate([dense_radii, chain_radii[-1:]], axis=0)
    return dense_points, dense_radii

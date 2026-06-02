from __future__ import annotations

import numpy as np

# ============================================================================
# 位姿数学工具模块
#
# 主要功能：
#   1. 将 4x4 齐次变换拆成位置 + 6D 旋转表示；
#   2. 计算两个 TCP 姿态之间的角度误差；
#   3. 将位置误差 / 位置雅可比从世界坐标系转换到目标坐标系。
#
# 主要输入：
#   transform        # np.ndarray(4, 4)，齐次变换矩阵
#   rot6d_batch      # np.ndarray(N, 6)，当前姿态 6D 表示
#   target_rot6d     # np.ndarray(6,) 或 np.ndarray(N, 6)，目标姿态 6D 表示
#   position_delta   # np.ndarray(..., 3)，位置误差
#
# 主要输出：
#   pos              # np.ndarray(3,)，位置
#   rot6d            # np.ndarray(6,)，姿态 6D 表示
#   ori_err          # np.ndarray(N,)，姿态角误差，单位 rad
#   weighted_delta   # np.ndarray(..., 3)，指定坐标系下的位置误差
#
# 调用示例：
#   pos, rot6d = transform_to_pos_rot6d(tcp_transform)
#   err_rad = orientation_error(rot6d[None, :], target_rot6d)[0]
# ============================================================================


def normalize(v, eps=1e-8):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def rot6d_to_matrix(rot6d):
    x_raw = rot6d[..., 0:3]
    y_raw = rot6d[..., 3:6]
    x = normalize(x_raw)
    z = normalize(np.cross(x, y_raw))
    y = normalize(np.cross(z, x))
    return np.stack([x, y, z], axis=-1)


def transform_to_pos_rot6d(transform):
    transform = np.asarray(transform, dtype=np.float32)
    if transform.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 transform matrix, got shape {transform.shape}")
    pos = transform[:3, 3].copy()
    rot = transform[:3, :3].copy()
    return pos, np.concatenate([rot[:, 0], rot[:, 1]], axis=0).astype(np.float32)


def orientation_error(rot6d_batch, target_rot6d):
    r_current = rot6d_to_matrix(rot6d_batch)
    r_target = rot6d_to_matrix(np.broadcast_to(target_rot6d, rot6d_batch.shape))
    rel = np.einsum("...ji,...jk->...ik", r_target, r_current)
    trace = np.clip(np.trace(rel, axis1=-2, axis2=-1), -1.0, 3.0)
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return np.arccos(cos_theta)


def orientation_error_vector(current_rot6d, target_rot6d):
    current_rot = rot6d_to_matrix(np.asarray(current_rot6d, dtype=np.float32))[0]
    target_rot = rot6d_to_matrix(np.asarray(target_rot6d, dtype=np.float32))[0]
    relative_rot = target_rot @ current_rot.T
    return 0.5 * np.array(
        [
            relative_rot[2, 1] - relative_rot[1, 2],
            relative_rot[0, 2] - relative_rot[2, 0],
            relative_rot[1, 0] - relative_rot[0, 1],
        ],
        dtype=np.float32,
    )


def express_position_delta(position_delta, target_rot6d, frame="world"):
    position_delta = np.asarray(position_delta, dtype=np.float32)
    if str(frame) != "target":
        return position_delta
    target_rot = rot6d_to_matrix(np.asarray(target_rot6d, dtype=np.float32)[None, :])[0]
    return np.einsum("...j,ji->...i", position_delta, target_rot).astype(np.float32)


def express_position_jacobian(position_jacobian, target_rot6d, frame="world"):
    position_jacobian = np.asarray(position_jacobian, dtype=np.float32)
    if str(frame) != "target":
        return position_jacobian
    target_rot = rot6d_to_matrix(np.asarray(target_rot6d, dtype=np.float32)[None, :])[0]
    return (target_rot.T @ position_jacobian).astype(np.float32)

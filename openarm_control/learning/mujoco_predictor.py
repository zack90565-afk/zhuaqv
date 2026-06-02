from __future__ import annotations

import mujoco
import numpy as np

from openarm_control.robot.openarm_constants import (
    LEFT_BODY_NAMES,
    LEFT_ROOT_BODY_NAME,
    LEFT_TCP_BODY_NAME,
)


class MuJoCoPredictor:
    """MuJoCo-backed kinematic predictor with the same feature layout as Predictor.

    The output feature vector is 69-D:
      link1 rot6d,
      then link2/link3/link4/link5/link6/link7/tcp as pos + rot6d.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        qpos_indices,
        dof_indices,
        q_mins,
        q_maxs,
        root_body_name: str = LEFT_ROOT_BODY_NAME,
        body_names: tuple[str, ...] | list[str] = LEFT_BODY_NAMES,
        tcp_body_name: str = LEFT_TCP_BODY_NAME,
    ):
        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(self.model, self.data)

        self.qpos_indices = [int(index) for index in qpos_indices]
        self.dof_indices = [int(index) for index in dof_indices]
        self.q_mins = np.asarray(q_mins, dtype=np.float32)
        self.q_maxs = np.asarray(q_maxs, dtype=np.float32)
        self.root_body_name = str(root_body_name)
        self.body_names = list(body_names)
        self.tcp_body_name = str(tcp_body_name)

        self.root_body_id = self._body_id(self.root_body_name)
        self.body_ids = [self._body_id(name) for name in self.body_names]
        self.tcp_body_id = self._body_id(self.tcp_body_name)
        self._base_qpos = self.data.qpos.copy()
        self._base_qvel = self.data.qvel.copy()

    def sync_base_state_from_model(self) -> None:
        self._base_qpos = self.data.qpos.copy()
        self._base_qvel = self.data.qvel.copy()
        mujoco.mj_forward(self.model, self.data)

    def _body_id(self, body_name: str) -> int:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"MuJoCo model is missing body '{body_name}'.")
        return int(body_id)

    def _apply_q(self, q) -> None:
        q = np.asarray(q, dtype=np.float32).reshape(7)
        self.data.qpos[:] = self._base_qpos
        self.data.qvel[:] = self._base_qvel
        self.data.qvel[:] = 0.0
        for qpos_index, q_value in zip(self.qpos_indices, q):
            self.data.qpos[qpos_index] = float(q_value)
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _rot6d_from_body(self, body_id: int) -> np.ndarray:
        rot = self.data.xmat[body_id].reshape(3, 3)
        return np.concatenate([rot[:, 0], rot[:, 1]], axis=0).astype(np.float32)

    def _pos_rot6d_from_body(self, body_id: int) -> np.ndarray:
        pos = self.data.xpos[body_id].astype(np.float32)
        return np.concatenate([pos, self._rot6d_from_body(body_id)], axis=0).astype(np.float32)

    def predict(self, q_batch, batch_size: int | None = None) -> np.ndarray:
        del batch_size
        q_batch = np.asarray(q_batch, dtype=np.float32)
        if q_batch.ndim == 1:
            q_batch = q_batch[None, :]
        if q_batch.ndim != 2 or q_batch.shape[1] != 7:
            raise ValueError(f"Expected q_batch shape [N, 7], got {q_batch.shape}")

        pose_batch = np.zeros((q_batch.shape[0], 69), dtype=np.float32)
        for row_idx, q in enumerate(q_batch):
            self._apply_q(np.clip(q, self.q_mins, self.q_maxs))
            features = [self._rot6d_from_body(self.root_body_id)]
            features.extend(self._pos_rot6d_from_body(body_id) for body_id in self.body_ids)
            pose_batch[row_idx] = np.concatenate(features, axis=0).astype(np.float32)
        return pose_batch

    def compute_tcp_pose_jacobian(self, q):
        q = np.asarray(q, dtype=np.float32)
        if q.ndim == 2 and q.shape == (1, 7):
            q = q[0]
        if q.shape != (7,):
            raise ValueError(f"Expected q shape [1, 7] or [7], got {q.shape}")

        self._apply_q(np.clip(q, self.q_mins, self.q_maxs))
        tcp_pose = self._pos_rot6d_from_body(self.tcp_body_id)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacBody(self.model, self.data, jacp, jacr, self.tcp_body_id)
        jacobian = np.zeros((9, 7), dtype=np.float32)
        jacobian[:3, :] = jacp[:, self.dof_indices].astype(np.float32)
        return tcp_pose[:3], tcp_pose[3:9], jacobian

    @staticmethod
    def split_pose_features(pose_batch):
        pose_batch = np.asarray(pose_batch, dtype=np.float32)
        return {
            "link2": pose_batch[:, 6:15],
            "link3": pose_batch[:, 15:24],
            "link4": pose_batch[:, 24:33],
            "link5": pose_batch[:, 33:42],
            "link6": pose_batch[:, 42:51],
            "link7": pose_batch[:, 51:60],
            "tcp": pose_batch[:, 60:69],
        }

    @classmethod
    def extract_tcp_pose(cls, pose_batch):
        tcp = cls.split_pose_features(pose_batch)["tcp"]
        return tcp[:, :3], tcp[:, 3:9]

    @classmethod
    def extract_link_points(cls, pose_batch):
        split = cls.split_pose_features(pose_batch)
        order = ["link2", "link3", "link4", "link5", "link6", "link7", "tcp"]
        return np.stack([split[name][:, :3] for name in order], axis=1)

    def close(self):
        return None

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from openarm_control.math.pose import rot6d_to_matrix
from openarm_control.robot.openarm_constants import LEFT_TCP_BODY_NAME

try:
    import tensorflow as tf
except ImportError as exc:  # pragma: no cover - runtime environment dependent
    raise ImportError(
        "TensorFlow is required for the extracted PINN predictor. "
        "Use the `pinn_openarm` environment before running this controller."
    ) from exc


tf.compat.v1.disable_eager_execution()


def _load_mujoco_model(xml_path: Path):
    import mujoco

    xml_path = Path(xml_path)
    return mujoco.MjModel.from_xml_path(str(xml_path))


def tf_translate(dx, dy, dz, batch_size):
    transform = tf.constant(
        [
            [1.0, 0.0, 0.0, dx],
            [0.0, 1.0, 0.0, dy],
            [0.0, 0.0, 1.0, dz],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=tf.float32,
    )
    return tf.tile(tf.expand_dims(transform, 0), [batch_size, 1, 1])


def tf_fixed_rot_x(angle, batch_size):
    c = math.cos(angle)
    s = math.sin(angle)
    rotation = tf.constant(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=tf.float32,
    )
    return tf.tile(tf.expand_dims(rotation, 0), [batch_size, 1, 1])


def tf_rot_x(q):
    c = tf.cos(q)
    s = tf.sin(q)
    zeros = tf.zeros_like(q)
    ones = tf.ones_like(q)
    return tf.stack(
        [
            tf.stack([ones, zeros, zeros, zeros], axis=-1),
            tf.stack([zeros, c, -s, zeros], axis=-1),
            tf.stack([zeros, s, c, zeros], axis=-1),
            tf.stack([zeros, zeros, zeros, ones], axis=-1),
        ],
        axis=1,
    )


def tf_rot_y(q):
    c = tf.cos(q)
    s = tf.sin(q)
    zeros = tf.zeros_like(q)
    ones = tf.ones_like(q)
    return tf.stack(
        [
            tf.stack([c, zeros, s, zeros], axis=-1),
            tf.stack([zeros, ones, zeros, zeros], axis=-1),
            tf.stack([-s, zeros, c, zeros], axis=-1),
            tf.stack([zeros, zeros, zeros, ones], axis=-1),
        ],
        axis=1,
    )


def tf_rot_z(q):
    c = tf.cos(q)
    s = tf.sin(q)
    zeros = tf.zeros_like(q)
    ones = tf.ones_like(q)
    return tf.stack(
        [
            tf.stack([c, -s, zeros, zeros], axis=-1),
            tf.stack([s, c, zeros, zeros], axis=-1),
            tf.stack([zeros, zeros, ones, zeros], axis=-1),
            tf.stack([zeros, zeros, zeros, ones], axis=-1),
        ],
        axis=1,
    )


def extract_pos_rot6d(transform):
    pos = transform[:, 0:3, 3]
    rot_x = transform[:, 0:3, 0]
    rot_y = transform[:, 0:3, 1]
    return tf.concat([pos, rot_x, rot_y], axis=1)


def extract_rot6d(transform):
    rot_x = transform[:, 0:3, 0]
    rot_y = transform[:, 0:3, 1]
    return tf.concat([rot_x, rot_y], axis=1)


def matrix_to_rot6d(rotation: np.ndarray) -> np.ndarray:
    rotation = np.asarray(rotation, dtype=np.float32)
    return np.concatenate([rotation[..., :, 0], rotation[..., :, 1]], axis=-1).astype(np.float32)


class KinematicPINN:
    """Kinematic PINN used by the original OpenArm controller."""

    def __init__(self, layers, num_var_s=69, num_var_a=7, q_mins=None, q_maxs=None):
        if q_mins is not None and q_maxs is not None:
            self.lb = tf.convert_to_tensor(q_mins, dtype=tf.float32)
            self.ub = tf.convert_to_tensor(q_maxs, dtype=tf.float32)
        else:
            self.lb = tf.convert_to_tensor([-math.pi] * num_var_a, dtype=tf.float32)
            self.ub = tf.convert_to_tensor([math.pi] * num_var_a, dtype=tf.float32)

        self.kine_loss_weight = tf.ones([num_var_s], dtype=tf.float32)
        self.dyn_loss_weight = tf.ones([num_var_s], dtype=tf.float32) * 0.01
        self.weights, self.biases = self.initialize_NN(layers)

    def __call__(self, input_value, output_value=None):
        residual = self.neural_net(input_value, self.weights, self.biases)
        kine_output, dyn_output = self.physical_model(input_value, residual)
        if output_value is not None:
            kine_loss = tf.reduce_sum(
                self.kine_loss_weight * tf.reduce_mean(tf.square(kine_output - output_value), axis=0)
            )
            dyn_loss = tf.reduce_sum(
                self.dyn_loss_weight * tf.reduce_mean(tf.abs(dyn_output), axis=0)
            )
        else:
            kine_loss = None
            dyn_loss = None
        return kine_output, dyn_output, kine_loss, dyn_loss

    def initialize_NN(self, layers):
        weights = []
        biases = []
        for layer_idx in range(len(layers) - 1):
            in_dim = layers[layer_idx]
            out_dim = layers[layer_idx + 1]
            xavier_stddev = tf.sqrt(2.0 / (in_dim + out_dim))
            weight = tf.Variable(
                tf.random.truncated_normal([in_dim, out_dim], stddev=xavier_stddev),
                dtype=tf.float32,
            )
            bias = tf.Variable(tf.zeros([1, out_dim], dtype=tf.float32), dtype=tf.float32)
            weights.append(weight)
            biases.append(bias)
        return weights, biases

    def neural_net(self, x, weights, biases):
        hidden = 2.0 * (x - self.lb) / (self.ub - self.lb) - 1.0
        for layer_idx in range(len(weights) - 1):
            hidden = tf.tanh(tf.add(tf.matmul(hidden, weights[layer_idx]), biases[layer_idx]))
        return tf.add(tf.matmul(hidden, weights[-1]), biases[-1])

    def openarm_nominal_fk(self, q):
        batch = tf.shape(q)[0]
        q1, q2, q3, q4, q5, q6, q7 = [q[:, idx] for idx in range(7)]

        t_base = tf.matmul(tf_translate(0.0, 0.031, 0.698, batch), tf_fixed_rot_x(-math.pi / 2, batch))
        a1 = tf.matmul(t_base, tf.matmul(tf_translate(0.0, 0.0, 0.0625, batch), tf_rot_z(q1)))
        a2 = tf.matmul(
            a1,
            tf.matmul(tf.matmul(tf_translate(-0.0301, 0.0, 0.06, batch), tf_fixed_rot_x(-math.pi / 2, batch)), tf_rot_x(-q2)),
        )
        a3 = tf.matmul(a2, tf.matmul(tf_translate(0.0301, 0.0, 0.06625, batch), tf_rot_z(q3)))
        a4 = tf.matmul(a3, tf.matmul(tf_translate(0.0, 0.0315, 0.15375, batch), tf_rot_y(q4)))
        a5 = tf.matmul(a4, tf.matmul(tf_translate(0.0, -0.0315, 0.0955, batch), tf_rot_z(q5)))
        a6 = tf.matmul(a5, tf.matmul(tf_translate(0.0375, 0.0, 0.1205, batch), tf_rot_x(q6)))
        a7 = tf.matmul(a6, tf.matmul(tf_translate(-0.0375, 0.0, 0.0, batch), tf_rot_y(-q7)))
        a_tcp = tf.matmul(a7, tf_translate(1e-06, -0.0045, 0.1801, batch))

        return tf.concat(
            [
                extract_rot6d(a1),
                extract_pos_rot6d(a2),
                extract_pos_rot6d(a3),
                extract_pos_rot6d(a4),
                extract_pos_rot6d(a5),
                extract_pos_rot6d(a6),
                extract_pos_rot6d(a7),
                extract_pos_rot6d(a_tcp),
            ],
            axis=1,
        )

    def physical_model(self, input_value, residual):
        nominal_pose = self.openarm_nominal_fk(input_value)
        pred_true_pose = nominal_pose + residual
        return pred_true_pose, residual


class Predictor:
    """TensorFlow-backed kinematic PINN predictor."""

    def __init__(
        self,
        checkpoint_dir: Path,
        xml_path: Path,
        layers: tuple[int, int, int, int, int] = (7, 128, 128, 128, 69),
        predict_batch_size: int = 4096,
    ):
        self.checkpoint_path = self._resolve_checkpoint_path(checkpoint_dir)
        self.xml_path = Path(xml_path).resolve()
        self.predict_batch_size = int(predict_batch_size)
        self.q_mins, self.q_maxs, self.qpos_indices = self._load_joint_limits(self.xml_path)

        self.graph = tf.Graph()
        with self.graph.as_default():
            self.q_input = tf.compat.v1.placeholder(tf.float32, shape=[None, 7], name="q_input")
            self.model = KinematicPINN(
                list(layers),
                num_var_s=69,
                num_var_a=7,
                q_mins=self.q_mins,
                q_maxs=self.q_maxs,
            )
            self.pose_tensor, self.residual_tensor, _, _ = self.model(self.q_input)
            self.tcp_pose_tensor = self.pose_tensor[:, 60:69]
            jacobian_rows = []
            for feature_idx in range(9):
                grad = tf.gradients(self.tcp_pose_tensor[0, feature_idx], self.q_input)[0]
                jacobian_rows.append(grad[0])
            self.tcp_pose_jacobian_tensor = tf.stack(jacobian_rows, axis=0, name="tcp_pose_jacobian")
            self.saver = tf.compat.v1.train.Saver()
            session_config = tf.compat.v1.ConfigProto()
            if hasattr(session_config, "gpu_options"):
                session_config.gpu_options.allow_growth = True
            self.session = tf.compat.v1.Session(graph=self.graph, config=session_config)
            self.session.run(tf.compat.v1.global_variables_initializer())
            self.saver.restore(self.session, str(self.checkpoint_path))

        self.world_rotation, self.world_translation = self._compute_world_alignment()

    @staticmethod
    def _resolve_checkpoint_path(checkpoint_dir: Path) -> Path:
        checkpoint_dir = Path(checkpoint_dir)
        if checkpoint_dir.is_file():
            return checkpoint_dir
        candidate = checkpoint_dir / "model.ckpt"
        if Path(str(candidate) + ".index").exists() or candidate.exists():
            return candidate
        raise FileNotFoundError(f"Could not find TensorFlow checkpoint under: {checkpoint_dir}")

    @staticmethod
    def _load_joint_limits(xml_path: Path) -> tuple[np.ndarray, np.ndarray, list[int]]:
        import mujoco

        model = _load_mujoco_model(xml_path)
        joint_names = [f"openarm_left_joint{i}" for i in range(1, 8)]
        q_mins = []
        q_maxs = []
        qpos_indices = []
        for joint_name in joint_names:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            q_min, q_max = model.jnt_range[joint_id]
            q_mins.append(q_min)
            q_maxs.append(q_max)
            qpos_indices.append(int(model.jnt_qposadr[joint_id]))
        return np.asarray(q_mins, dtype=np.float32), np.asarray(q_maxs, dtype=np.float32), qpos_indices

    def _compute_world_alignment(self) -> tuple[np.ndarray, np.ndarray]:
        import mujoco

        model = _load_mujoco_model(self.xml_path)
        data = mujoco.MjData(model)
        q_zero = np.zeros((1, 7), dtype=np.float32)
        predicted_pose = self.session.run(self.pose_tensor, feed_dict={self.q_input: q_zero})[0]
        predicted_tcp = predicted_pose[60:63]
        predicted_tcp_rot = rot6d_to_matrix(predicted_pose[63:69][None, :])[0]

        data.qvel[:] = 0.0
        for qpos_index in self.qpos_indices:
            data.qpos[qpos_index] = 0.0
        mujoco.mj_forward(model, data)
        tcp_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, LEFT_TCP_BODY_NAME)
        if tcp_body_id < 0:
            raise ValueError(f"MuJoCo model is missing body '{LEFT_TCP_BODY_NAME}'.")
        mujoco_tcp = data.xpos[tcp_body_id].copy()
        mujoco_tcp_rot = data.xmat[tcp_body_id].reshape(3, 3).copy()

        world_rotation = mujoco_tcp_rot @ predicted_tcp_rot.T
        u, _, vt = np.linalg.svd(world_rotation)
        world_rotation = u @ vt
        if np.linalg.det(world_rotation) < 0.0:
            u[:, -1] *= -1.0
            world_rotation = u @ vt
        world_translation = mujoco_tcp - world_rotation @ predicted_tcp
        return world_rotation.astype(np.float32), world_translation.astype(np.float32)

    def _rotate_rot6d_batch(self, rot6d_batch: np.ndarray) -> np.ndarray:
        rotation_batch = rot6d_to_matrix(rot6d_batch)
        aligned_rotation_batch = np.einsum("ij,njk->nik", self.world_rotation, rotation_batch)
        return matrix_to_rot6d(aligned_rotation_batch)

    def _apply_world_alignment(self, pose_batch: np.ndarray) -> np.ndarray:
        if pose_batch.size == 0:
            return pose_batch
        pose_batch = pose_batch.copy()
        pose_batch[:, 0:6] = self._rotate_rot6d_batch(pose_batch[:, 0:6])
        for start in (6, 15, 24, 33, 42, 51, 60):
            pose_batch[:, start : start + 3] = (
                np.einsum("ij,nj->ni", self.world_rotation, pose_batch[:, start : start + 3])
                + self.world_translation[None, :]
            )
            pose_batch[:, start + 3 : start + 9] = self._rotate_rot6d_batch(pose_batch[:, start + 3 : start + 9])
        return pose_batch

    def predict(self, q_batch, batch_size: int | None = None) -> np.ndarray:
        q_batch = np.asarray(q_batch, dtype=np.float32)
        if q_batch.ndim == 1:
            q_batch = q_batch[None, :]
        if q_batch.shape[1] != 7:
            raise ValueError(f"Expected q_batch shape [N, 7], got {q_batch.shape}")

        batch_size = self.predict_batch_size if batch_size is None else int(batch_size)
        outputs = []
        for start in range(0, len(q_batch), batch_size):
            chunk = q_batch[start : start + batch_size]
            pred = self.session.run(self.pose_tensor, feed_dict={self.q_input: chunk})
            outputs.append(pred)
        pose_batch = np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 69), dtype=np.float32)
        return self._apply_world_alignment(pose_batch)

    def compute_tcp_pose_jacobian(self, q):
        q = np.asarray(q, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        if q.shape != (1, 7):
            raise ValueError(f"Expected q shape [1, 7] or [7], got {q.shape}")

        pose, jacobian = self.session.run(
            [self.tcp_pose_tensor, self.tcp_pose_jacobian_tensor],
            feed_dict={self.q_input: q},
        )
        tcp_pose = pose[0].astype(np.float32)
        tcp_pose[:3] = self.world_rotation @ tcp_pose[:3] + self.world_translation
        tcp_pose[3:9] = self._rotate_rot6d_batch(tcp_pose[3:9][None, :])[0]

        aligned_jacobian = jacobian.astype(np.float32)
        aligned_jacobian[:3, :] = self.world_rotation @ aligned_jacobian[:3, :]
        aligned_jacobian[3:6, :] = self.world_rotation @ aligned_jacobian[3:6, :]
        aligned_jacobian[6:9, :] = self.world_rotation @ aligned_jacobian[6:9, :]
        return tcp_pose[:3], tcp_pose[3:9], aligned_jacobian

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
        self.session.close()

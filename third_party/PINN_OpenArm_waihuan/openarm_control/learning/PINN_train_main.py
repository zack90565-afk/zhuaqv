"""PINN 训练、评估与推理入口。

输入:
- 训练数据 CSV、检查点目录、训练超参数和 MuJoCo 模型路径。

输出:
- 训练后的模型权重、评估图表以及可供控制模块调用的预测器对象。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import time
from pathlib import Path

from ..config import DEFAULT_PINN_EVAL_CONFIG
from ..config import DEFAULT_PINN_TRAIN_CONFIG
from ..config import DEFAULT_PREDICTOR_CONFIG
from ..config import PinnEvalConfig
from ..config import PinnTrainConfig
from ..config import PredictorConfig

try:
    import tensorflow as tf
except ImportError:
    tf = None

if tf is not None:
    tf.compat.v1.enable_eager_execution()

try:
    from PINN_urdf_dynamics import urdf_inverse_dynamics
except ImportError:
    urdf_inverse_dynamics = None


def _require_tensorflow():
    if tf is None:
        raise ImportError(
            "TensorFlow is required for PINN training/inference but is not installed in the current Python environment."
        )


def _require_training_dependencies():
    _require_tensorflow()
    if urdf_inverse_dynamics is None:
        raise ImportError(
            "PINN_urdf_dynamics.py is required for training/evaluation but could not be imported."
        )


def _load_mujoco_model(xml_path):
    import mujoco

    xml_path = Path(xml_path)
    try:
        return mujoco.MjModel.from_xml_path(str(xml_path))
    except ValueError:
        project_root = Path(__file__).resolve().parent
        os.chdir(project_root)
        try:
            relative_path = xml_path.resolve().relative_to(project_root)
        except ValueError:
            relative_path = xml_path
        return mujoco.MjModel.from_xml_path(str(relative_path))

# ==========================================
# 模块 1：网络结构定义
# ==========================================
if tf is not None:
    class PhysicsInformedNN(tf.keras.Model):
        def __init__(self, input_dim=21, output_dim=7):
            super(PhysicsInformedNN, self).__init__()
            self.dense1 = tf.keras.layers.Dense(256, activation='tanh')
            self.dense2 = tf.keras.layers.Dense(256, activation='tanh')
            self.dense3 = tf.keras.layers.Dense(256, activation='tanh')
            self.out_layer = tf.keras.layers.Dense(output_dim, activation='linear')

        def call(self, inputs):
            x = self.dense1(inputs)
            x = self.dense2(x)
            x = self.dense3(x)
            ddq_pred = self.out_layer(x)  # 输出带物理单位的加速度 (rad/s^2)
            return ddq_pred
else:
    class PhysicsInformedNN:
        def __init__(self, *args, **kwargs):
            _require_tensorflow()

# ==========================================
# 模块 2：数据处理工具类
# ==========================================
class DataProcessor:
    @staticmethod
    def normalize(data, min_val, max_val):
        """对单个数据块执行线性归一化。

        输入:
        - 原始数据数组以及对应的最小/最大统计量。

        输出:
        - 落在 `[-1, 1]` 区间内的归一化结果。
        """

        range_val = np.where((max_val - min_val) == 0, 1e-6, max_val - min_val)
        return 2.0 * (data - min_val) / range_val - 1.0

    @classmethod
    def process_and_get_params(cls, df):
        """处理原始 DataFrame，提取特征并生成归一化参数"""
        q_data = df[[f'q_{i}' for i in range(1, 8)]].values.astype(np.float32)
        dq_data = df[[f'dq_{i}' for i in range(1, 8)]].values.astype(np.float32)
        tau_data = df[[f'ctrl_{i}' for i in range(1, 8)]].values.astype(np.float32)
        ddq_true = df[[f'ddq_true_{i}' for i in range(1, 8)]].values.astype(np.float32)
        
        # 生成归一化限幅 (扩展 10% 边界防越界)
        norm_params = {
            'q_min': np.min(q_data, axis=0),   'q_max': np.max(q_data, axis=0),
            'dq_min': np.min(dq_data, axis=0) * 1.1, 'dq_max': np.max(dq_data, axis=0) * 1.1,
            'tau_min': np.min(tau_data, axis=0) * 1.1, 'tau_max': np.max(tau_data, axis=0) * 1.1
        }
        return q_data, dq_data, tau_data, ddq_true, norm_params

    @classmethod
    def apply_normalization(cls, q, dq, tau, norm_params):
        """应用归一化并拼接为 21 维输入"""
        q_norm = cls.normalize(q, norm_params['q_min'], norm_params['q_max'])
        dq_norm = cls.normalize(dq, norm_params['dq_min'], norm_params['dq_max'])
        tau_norm = cls.normalize(tau, norm_params['tau_min'], norm_params['tau_max'])
        return np.concatenate([q_norm, dq_norm, tau_norm], axis=-1)

# ==========================================
# 模块 3：训练核心封装
# ==========================================
def train(
    data_csv=None,
    ckpt_dir=None,
    epochs=None,
    batch_size=None,
    lr=None,
    val_split=None,
    shuffle_buffer=None,
    config: PinnTrainConfig | None = None,
):
    """训练 PINN 模型。

    输入:
    - 训练数据 CSV、检查点目录和训练超参数。
    - 或传入统一训练配置 `config`。

    输出:
    - 训练完成的模型参数、损失曲线和检查点文件。
    """

    config = DEFAULT_PINN_TRAIN_CONFIG if config is None else config
    data_csv = Path(config.data_csv if data_csv is None else data_csv)
    ckpt_dir = Path(config.ckpt_dir if ckpt_dir is None else ckpt_dir)
    epochs = int(config.epochs if epochs is None else epochs)
    batch_size = int(config.batch_size if batch_size is None else batch_size)
    lr = float(config.lr if lr is None else lr)
    val_split = float(config.val_split if val_split is None else val_split)
    shuffle_buffer = int(config.shuffle_buffer if shuffle_buffer is None else shuffle_buffer)

    _require_training_dependencies()
    print(f"\n[Train] 启动 PINN 训练流程...")
    print(f"[Train] 数据集: {data_csv}")
    
    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)

    # 1. 加载与处理数据
    df = pd.read_csv(data_csv)
    q_data, dq_data, tau_data, ddq_true, norm_params = DataProcessor.process_and_get_params(df)
    inputs_norm = DataProcessor.apply_normalization(q_data, dq_data, tau_data, norm_params)
    
    # 保存归一化参数供推理使用
    norm_save_path = os.path.join(ckpt_dir, 'norm_params.npz')
    np.savez(norm_save_path, **norm_params)
    print(f"[Train] 归一化参数已保存至: {norm_save_path}")

    # 划分训练/验证集
    idx = np.random.permutation(len(df))
    val_size = int(len(df) * val_split)
    train_idx, val_idx = idx[val_size:], idx[:val_size]

    train_ds = tf.data.Dataset.from_tensor_slices((
        inputs_norm[train_idx], q_data[train_idx], dq_data[train_idx], tau_data[train_idx], ddq_true[train_idx]
    )).shuffle(shuffle_buffer).batch(batch_size)

    # 2. 初始化网络与物理常数
    model = PhysicsInformedNN()
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    
    w_data, w_phys = 1.0, 0.5
    tau_range = tf.constant(norm_params['tau_max'] - norm_params['tau_min'], dtype=tf.float32)
    tau_range = tf.where(tau_range == 0, tf.ones_like(tau_range), tau_range)

    # 3. 核心训练步 (支持 TF1.x 的 Defun 包装)
    @tf.function
    def train_step(b_in, b_q, b_dq, b_tau, b_ddq):
        with tf.GradientTape() as tape:
            ddq_pred = model(b_in)
            l_data = tf.reduce_mean(tf.square(ddq_pred - b_ddq))
            
            # URDF 纯张量物理算子计算理论力矩
            tau_theory = urdf_inverse_dynamics(b_q, b_dq, ddq_pred)
            F_bar = tau_theory - b_tau
            l_phys = tf.reduce_mean(tf.square(F_bar / tau_range))
            
            loss = w_data * l_data + w_phys * l_phys
            
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss, l_data, l_phys

    # 4. 执行训练循环
    print("[Train] 开始迭代训练...")
    for epoch in range(epochs):
        t_loss, d_loss, p_loss, steps = 0.0, 0.0, 0.0, 0
        for batch in train_ds:
            l, dl, pl = train_step(*batch)
            t_loss += l; d_loss += dl; p_loss += pl
            steps += 1
            
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch:03d} | Loss: {t_loss/steps:.6f} | Data: {d_loss/steps:.6f} | Phys: {p_loss/steps:.6f}")

    # 5. 保存模型权重
    weights_save_path = os.path.join(ckpt_dir, 'pinn_weights.h5')
    model.save_weights(weights_save_path)
    print(f"[Train] 训练完成！权重已保存至: {weights_save_path}")

# ==========================================
# 模块 4：验证与评估绘图封装
# ==========================================
def evaluate_and_plot_results(
    data_csv=None,
    ckpt_dir=None,
    num_samples=None,
    predict_batch_size=None,
    show_plot=None,
    config: PinnEvalConfig | None = None,
):
    """评估训练好的 PINN 并绘图。

    输入:
    - 数据 CSV、检查点目录和采样评估数量。
    - 或传入统一评估配置 `config`。

    输出:
    - 误差统计结果以及对比图像。
    """

    config = DEFAULT_PINN_EVAL_CONFIG if config is None else config
    data_csv = Path(config.data_csv if data_csv is None else data_csv)
    ckpt_dir = Path(config.ckpt_dir if ckpt_dir is None else ckpt_dir)
    num_samples = int(config.num_samples if num_samples is None else num_samples)
    predict_batch_size = int(config.predict_batch_size if predict_batch_size is None else predict_batch_size)
    show_plot = bool(config.show_plot if show_plot is None else show_plot)

    _require_training_dependencies()
    print(f"\n[Eval] 启动模型预测与评估模块...")
    
    # 1. 加载归一化字典
    norm_path = os.path.join(ckpt_dir, 'norm_params.npz')
    if not os.path.exists(norm_path):
        raise FileNotFoundError(f"找不到归一化参数文件: {norm_path}")
    norm_params = np.load(norm_path)

    # 2. 建立网络并加载权重
    model = PhysicsInformedNN()
    model(tf.zeros((1, 21))) # 初始化图结构
    weights_path = os.path.join(ckpt_dir, 'pinn_weights.h5')
    model.load_weights(weights_path)
    print(f"[Eval] 成功加载模型权重: {weights_path}")

    # 3. 读取评估数据
    df = pd.read_csv(data_csv).head(num_samples)
    q_data = df[[f'q_{i}' for i in range(1, 8)]].values.astype(np.float32)
    dq_data = df[[f'dq_{i}' for i in range(1, 8)]].values.astype(np.float32)
    tau_data = df[[f'ctrl_{i}' for i in range(1, 8)]].values.astype(np.float32)
    ddq_true = df[[f'ddq_true_{i}' for i in range(1, 8)]].values.astype(np.float32)

    # 4. 执行归一化与前向预测
    inputs_norm = DataProcessor.apply_normalization(q_data, dq_data, tau_data, norm_params)
    ddq_pred = model.predict(inputs_norm, batch_size=predict_batch_size)

    # 5. 画图
    plt.figure(figsize=(18, 5))
    joints_to_plot = [0, 3, 6] # 对应 Joint 1, 4, 7
    titles = ["Joint 1 (Base) Accel", "Joint 4 (Elbow) Accel", "Joint 7 (Wrist) Accel"]

    for i, jnt_idx in enumerate(joints_to_plot):
        plt.subplot(1, 3, i+1)
        plt.plot(ddq_true[:, jnt_idx], 'o-', label='Simulation True (MuJoCo)', markersize=4, alpha=0.7)
        plt.plot(ddq_pred[:, jnt_idx], 'x--', label='PINN Predicted', markersize=4, alpha=0.7)
        plt.title(titles[i])
        plt.xlabel("Time step")
        plt.ylabel("Angular Acceleration (rad/s^2)")
        plt.legend()
        plt.grid(True)

    plt.tight_layout()
    plot_path = os.path.join(ckpt_dir, 'ddq_prediction_comparison.png')
    plt.savefig(plot_path)
    print(f"[Eval] 预测完成！对比图已保存至: {plot_path}")
    if show_plot:
        plt.show()
    else:
        plt.close()


class Predictor:
    """供控制模块复用的 PINN 推理封装。

    输入:
    - 检查点目录和 MuJoCo 模型路径。

    输出:
    - 支持批量关节输入的末端位姿预测接口。
    """


    def __init__(self, checkpoint_dir=None, xml_path=None, layers=None, config: PredictorConfig | None = None):
        _require_tensorflow()

        import mujoco
        from .PINN_model import PhysicsInformedNN as KinematicPINN

        config = DEFAULT_PREDICTOR_CONFIG if config is None else config
        self.mujoco = mujoco
        self.KinematicPINN = KinematicPINN
        checkpoint_dir = config.checkpoint_dir if checkpoint_dir is None else checkpoint_dir
        xml_path = config.xml_path if xml_path is None else xml_path
        self.checkpoint_path = self._resolve_checkpoint_path(checkpoint_dir)
        self.xml_path = Path(xml_path).resolve()
        self.layers = list(config.layers if layers is None else layers)
        self.predict_batch_size = int(config.predict_batch_size)
        self.q_mins, self.q_maxs = self._load_joint_limits(self.xml_path)

        self.graph = tf.Graph()
        with self.graph.as_default():
            self.q_input = tf.compat.v1.placeholder(tf.float32, shape=[None, 7], name="q_input")
            self.model = self.KinematicPINN(
                self.layers,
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
            # 旧版 TensorFlow 在部分显卡环境下会一次性抢占大量显存，
            # 这里改为按需增长，并保留强制走 CPU 的环境变量开关。
            if hasattr(session_config, "gpu_options"):
                session_config.gpu_options.allow_growth = True
            if os.environ.get("OPENARM_FORCE_CPU", "").strip().lower() in {"1", "true", "yes", "on"}:
                session_config.device_count["GPU"] = 0
            self.session = tf.compat.v1.Session(graph=self.graph, config=session_config)
            self.session.run(tf.compat.v1.global_variables_initializer())
            self.saver.restore(self.session, str(self.checkpoint_path))

    @staticmethod
    def _resolve_checkpoint_path(checkpoint_dir):
        checkpoint_dir = Path(checkpoint_dir)
        if checkpoint_dir.is_file():
            return checkpoint_dir

        candidate = checkpoint_dir / "model.ckpt"
        if Path(str(candidate) + ".index").exists() or candidate.exists():
            return candidate

        raise FileNotFoundError(f"Could not find TensorFlow checkpoint under: {checkpoint_dir}")

    def _load_joint_limits(self, xml_path):
        model = _load_mujoco_model(xml_path)
        joint_names = [f"openarm_left_joint{i}" for i in range(1, 8)]
        q_mins, q_maxs = [], []
        for joint_name in joint_names:
            joint_id = self.mujoco.mj_name2id(model, self.mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            q_min, q_max = model.jnt_range[joint_id]
            q_mins.append(q_min)
            q_maxs.append(q_max)
        return np.asarray(q_mins, dtype=np.float32), np.asarray(q_maxs, dtype=np.float32)

    def predict(self, q_batch, batch_size=None):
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
        return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 69), dtype=np.float32)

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
        return tcp_pose[:3], tcp_pose[3:9], jacobian.astype(np.float32)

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
        if hasattr(self, "session"):
            self.session.close()

# ==========================================
# 模块 5：程序入口
# ==========================================
if __name__ == "__main__":
    # 直接读取统一配置中心中的默认训练/评估参数。
    train(config=DEFAULT_PINN_TRAIN_CONFIG)
    evaluate_and_plot_results(config=DEFAULT_PINN_EVAL_CONFIG)

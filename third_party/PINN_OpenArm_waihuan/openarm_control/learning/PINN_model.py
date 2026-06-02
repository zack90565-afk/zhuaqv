"""PINN 正运动学模型定义。

输入:
- 左臂关节角张量和训练阶段使用的超参数。

输出:
- 末端位置、姿态 6D 表示以及物理约束损失相关的网络计算图。
"""

import tensorflow as tf
import math

# ================= 张量运动学辅助算子 (Tensor Kinematics Operators) =================
def tf_translate(dx, dy, dz, batch_size):
    """构建平移齐次变换矩阵"""
    T = tf.constant([[1.0, 0.0, 0.0, dx],
                     [0.0, 1.0, 0.0, dy],
                     [0.0, 0.0, 1.0, dz],
                     [0.0, 0.0, 0.0, 1.0]], dtype=tf.float32)
    return tf.tile(tf.expand_dims(T, 0), [batch_size, 1, 1])

def tf_fixed_rot_x(angle, batch_size):
    """绕X轴的固定旋转矩阵"""
    c = math.cos(angle)
    s = math.sin(angle)
    R = tf.constant([[1.0, 0.0, 0.0, 0.0],
                     [0.0, c,  -s,  0.0],
                     [0.0, s,   c,  0.0],
                     [0.0, 0.0, 0.0, 1.0]], dtype=tf.float32)
    return tf.tile(tf.expand_dims(R, 0), [batch_size, 1, 1])

def tf_rot_x(q):
    """绕X轴的变量旋转矩阵"""
    c = tf.cos(q)
    s = tf.sin(q)
    zeros = tf.zeros_like(q)
    ones = tf.ones_like(q)
    r1 = tf.stack([ones, zeros, zeros, zeros], axis=-1)
    r2 = tf.stack([zeros, c, -s, zeros], axis=-1)
    r3 = tf.stack([zeros, s, c, zeros], axis=-1)
    r4 = tf.stack([zeros, zeros, zeros, ones], axis=-1)
    return tf.stack([r1, r2, r3, r4], axis=1)

def tf_rot_y(q):
    """绕Y轴的变量旋转矩阵"""
    c = tf.cos(q)
    s = tf.sin(q)
    zeros = tf.zeros_like(q)
    ones = tf.ones_like(q)
    r1 = tf.stack([c, zeros, s, zeros], axis=-1)
    r2 = tf.stack([zeros, ones, zeros, zeros], axis=-1)
    r3 = tf.stack([-s, zeros, c, zeros], axis=-1)
    r4 = tf.stack([zeros, zeros, zeros, ones], axis=-1)
    return tf.stack([r1, r2, r3, r4], axis=1)

def tf_rot_z(q):
    """绕Z轴的变量旋转矩阵"""
    c = tf.cos(q)
    s = tf.sin(q)
    zeros = tf.zeros_like(q)
    ones = tf.ones_like(q)
    r1 = tf.stack([c, -s, zeros, zeros], axis=-1)
    r2 = tf.stack([s, c, zeros, zeros], axis=-1)
    r3 = tf.stack([zeros, zeros, ones, zeros], axis=-1)
    r4 = tf.stack([zeros, zeros, zeros, ones], axis=-1)
    return tf.stack([r1, r2, r3, r4], axis=1)

def extract_pos_rot6d(T_matrix):
    """提取 3维位置 + 6维旋转 (9维)"""
    pos = T_matrix[:, 0:3, 3]
    rot_x = T_matrix[:, 0:3, 0]
    rot_y = T_matrix[:, 0:3, 1]
    return tf.concat([pos, rot_x, rot_y], axis=1)

def extract_rot6d(T_matrix):
    """仅提取 6维旋转"""
    rot_x = T_matrix[:, 0:3, 0]
    rot_y = T_matrix[:, 0:3, 1]
    return tf.concat([rot_x, rot_y], axis=1)


# ================= 物理信息神经网络主体 (PINN Model) =================
class PhysicsInformedNN(object):
    """左臂正运动学 PINN 模型。

    输入:
    - 关节角张量、网络宽度深度和训练配置。

    输出:
    - 末端位姿预测结果以及训练时需要的约束损失。
    """

    def __init__(self, layers, num_var_s=69, num_var_a=7, q_mins=None, q_maxs=None):
        """
        layers: 神经网络层级列表，例如 [7, 128, 128, 128, 69]
        num_var_a: 输入维度 (7个关节角)
        num_var_s: 输出特征维度 (去除link8后的69维位姿特征)
        q_mins, q_maxs: 从 XML 中读取的真实关节限幅列表
        """
        # 精确归一化边界：如果传入了真实的限幅，则使用真实限幅；否则退化为默认的 -PI 到 PI
        if q_mins is not None and q_maxs is not None:
            self.lb = tf.convert_to_tensor(q_mins, dtype=tf.float32)
            self.ub = tf.convert_to_tensor(q_maxs, dtype=tf.float32)
        else:
            self.lb = tf.convert_to_tensor([-math.pi] * num_var_a, dtype=tf.float32)    
            self.ub = tf.convert_to_tensor([math.pi] * num_var_a, dtype=tf.float32)
        
        # 损失函数权重矩阵
        self.kine_loss_weight = tf.ones([num_var_s], dtype=tf.float32)
        # 物理正则化权重较小，防止网络不拟合任务，只想着把残差降为0
        self.dyn_loss_weight = tf.ones([num_var_s], dtype=tf.float32) * 0.01 
        
        self.num_var_s = num_var_s
        self.num_var_a = num_var_a

        # 初始化网络权重
        self.weights, self.biases = self.initialize_NN(layers)

    def __call__(self, input_value, output_value=None):
        """前向传播与 Loss 计算"""
        # 1. 神经网络仅预测"残差 (Residual)"
        input_value_t = self.neural_net(input_value, self.weights, self.biases)
        
        # 2. 物理耦合：将残差加上理论名义位姿，得出最终位姿
        kine_output, dyn_output = self.physical_model(input_value, input_value_t)
        
        # 3. 计算 Loss
        if output_value is not None:
            # Task Loss (kine_loss): 最终预测位姿逼近 CSV 中的真实位姿
            kine_loss = tf.reduce_sum(self.kine_loss_weight * tf.reduce_mean(tf.square(kine_output - output_value), axis=0))
            # Physics Reg Loss (dyn_loss): 惩罚过大的变形预测，强制网络在物理先验附近探索
            dyn_loss = tf.reduce_sum(self.dyn_loss_weight * tf.reduce_mean(tf.abs(dyn_output), axis=0))
        else:
            kine_loss = None
            dyn_loss = None
            
        return kine_output, dyn_output, kine_loss, dyn_loss
            
    def initialize_NN(self, layers):
        weights = []
        biases = []
        num_layers = len(layers)
        for l in range(0, num_layers - 1):
            W = self.xavier_init(size=[layers[l], layers[l + 1]])
            b = tf.Variable(tf.zeros([1, layers[l + 1]], dtype=tf.float32), dtype=tf.float32)
            weights.append(W)
            biases.append(b)
        return weights, biases

    def xavier_init(self, size):
        in_dim = size[0]
        out_dim = size[1]
        xavier_stddev = tf.sqrt(2.0 / (in_dim + out_dim))
        return tf.Variable(
            tf.random.truncated_normal([in_dim, out_dim], stddev=xavier_stddev),
            dtype=tf.float32,
        )

    def neural_net(self, X, weights, biases):
        num_layers = len(weights) + 1
        # 输入归一化至 [-1, 1] (lb和ub现在是精确的真实限幅)
        H = 2.0 * (X - self.lb) / (self.ub - self.lb) - 1.0
        for l in range(0, num_layers - 2):
            W = weights[l]
            b = biases[l]
            H = tf.tanh(tf.add(tf.matmul(H, W), b))
        W = weights[-1]
        b = biases[-1]
        Y = tf.add(tf.matmul(H, W), b)
        return Y
    
    def openarm_nominal_fk(self, q):
        """
        核心物理引擎：OpenArm 左臂张量运动学正解树
        返回: (Batch, 69)
        """
        B = tf.shape(q)[0]
        q1, q2, q3, q4, q5, q6, q7 = q[:,0], q[:,1], q[:,2], q[:,3], q[:,4], q[:,5], q[:,6]
        
        # 0. 基座变换 (Base to Link0)
        T_base = tf_translate(0.0, 0.031, 0.698, B)
        T_base_rot = tf_fixed_rot_x(-math.pi/2, B) 
        T0 = tf.matmul(T_base, T_base_rot)
        
        # 1. Link1
        T1_trans = tf_translate(0.0, 0.0, 0.0625, B)
        T1_rot = tf_rot_z(q1)
        A1 = tf.matmul(T0, tf.matmul(T1_trans, T1_rot))
        
        # 2. Link2
        T2_trans = tf_translate(-0.0301, 0.0, 0.06, B)
        T2_fix = tf_fixed_rot_x(-math.pi/2, B)
        T2_rot = tf_rot_x(-q2) 
        A2 = tf.matmul(A1, tf.matmul(tf.matmul(T2_trans, T2_fix), T2_rot))
        
        # 3. Link3
        T3_trans = tf_translate(0.0301, 0.0, 0.06625, B)
        T3_rot = tf_rot_z(q3)
        A3 = tf.matmul(A2, tf.matmul(T3_trans, T3_rot))
        
        # 4. Link4
        T4_trans = tf_translate(0.0, 0.0315, 0.15375, B)
        T4_rot = tf_rot_y(q4)
        A4 = tf.matmul(A3, tf.matmul(T4_trans, T4_rot))
        
        # 5. Link5
        T5_trans = tf_translate(0.0, -0.0315, 0.0955, B)
        T5_rot = tf_rot_z(q5)
        A5 = tf.matmul(A4, tf.matmul(T5_trans, T5_rot))
        
        # 6. Link6
        T6_trans = tf_translate(0.0375, 0.0, 0.1205, B)
        T6_rot = tf_rot_x(q6)
        A6 = tf.matmul(A5, tf.matmul(T6_trans, T6_rot))
        
        # 7. Link7
        T7_trans = tf_translate(-0.0375, 0.0, 0.0, B)
        T7_rot = tf_rot_y(-q7)
        A7 = tf.matmul(A6, tf.matmul(T7_trans, T7_rot))
        
        # 8. TCP (合并了 link8 与 hand 的平移补偿)
        T_tcp_total_offset = tf_translate(1e-06, -0.0045, 0.1801, B)
        A_tcp = tf.matmul(A7, T_tcp_total_offset)

        # 拼接 69 维物理先验特征层
        out_link1 = extract_rot6d(A1)        # 6 dims
        out_link2 = extract_pos_rot6d(A2)    # 9 dims
        out_link3 = extract_pos_rot6d(A3)    # 9 dims
        out_link4 = extract_pos_rot6d(A4)    # 9 dims
        out_link5 = extract_pos_rot6d(A5)    # 9 dims
        out_link6 = extract_pos_rot6d(A6)    # 9 dims
        out_link7 = extract_pos_rot6d(A7)    # 9 dims
        out_tcp   = extract_pos_rot6d(A_tcp) # 9 dims

        nominal_fk_tensor = tf.concat([
            out_link1, out_link2, out_link3, out_link4, 
            out_link5, out_link6, out_link7, out_tcp 
        ], axis=1)

        return nominal_fk_tensor

    def physical_model(self, input_value, input_value_t):
        """
        物理层：名义位姿 + 神经网络残差 = 最终位姿预测
        """
        input_q = input_value               # (Batch, 7)
        network_residual = input_value_t    # (Batch, 69)
        
        # 计算理论位姿
        nominal_pose = self.openarm_nominal_fk(input_q)
        
        # 叠加残差
        pred_true_pose = nominal_pose + network_residual
        
        kine_output = pred_true_pose        # 输出 1：完整最终位姿
        dyn_output = network_residual       # 输出 2：网络预测的纯误差部分
        
        return kine_output, dyn_output

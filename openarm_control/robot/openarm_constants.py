from __future__ import annotations

import numpy as np

# ============================================================================
# OpenArm 命名常量模块
#
# 主要功能：
#   统一保存 MuJoCo XML 中左臂、TCP、碰撞体、静态障碍物的 body/geom/joint 名称。
#
# 主要输入：
#   无运行时输入。本模块只提供常量。
#
# 主要输出：
#   LEFT_JOINT_NAMES                    # list[str]，左臂 7 个关节名称
#   LEFT_ACTUATOR_NAMES                 # list[str]，左臂 7 个执行器名称
#   LEFT_TCP_BODY_NAME                  # str，左手 TCP body 名称
#   LEFT_FINGER_JOINT_NAMES             # list[str]，左夹爪关节名称
#   DEFAULT_INNER_KP/KD                 # np.ndarray(7,)，左臂内环默认增益
#
# 调用示例：
#   joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, LEFT_JOINT_NAMES[0])
# ============================================================================

LEFT_JOINT_NAMES = [f"openarm_left_joint{i}" for i in range(1, 8)]
LEFT_ACTUATOR_NAMES = [f"left_joint{i}_ctrl" for i in range(1, 8)]
ROBOT_BASE_BODY_NAME = "openarm_body_link0"
LEFT_ROOT_BODY_NAME = "openarm_left_link1"
LEFT_TCP_BODY_NAME = "openarm_left_hand_tcp"
LEFT_BODY_NAMES = [f"openarm_left_link{i}" for i in range(2, 8)] + ["openarm_left_hand_tcp"]
LEFT_FINGER_JOINT_NAMES = ["openarm_left_finger_joint1", "openarm_left_finger_joint2"]
LEFT_FINGER_ACTUATOR_NAMES = ["left_finger1_ctrl", "left_finger2_ctrl"]
TCP_ATTACHED_COLLISION_GEOM_NAMES = [
    "openarm_left_hand_collision",
    "openarm_left_right_finger_collision",
    "openarm_left_left_finger_collision",
]
RIGHT_OBSTACLE_BODIES = [
    "openarm_body_link0",
    "openarm_right_link2",
    "openarm_right_link3",
    "openarm_right_link4",
    "openarm_right_link5",
    "openarm_right_link6",
    "openarm_right_link7",
    "openarm_right_hand_tcp",
]
SCENE_OBJECT_COLLISION_BODIES = ("ramekin_model", "mug_model")

DEFAULT_INNER_KP = np.array([3860.0, 3860.0, 2580.0, 2050.0, 8050.0, 6500.0, 5700.0], dtype=np.float64)
DEFAULT_INNER_KD = np.array([300.0, 300.0, 198.0, 150.0, 535.0, 430.0, 348.0], dtype=np.float64)

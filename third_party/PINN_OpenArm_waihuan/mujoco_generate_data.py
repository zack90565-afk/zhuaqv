"""兼容入口：转发到分类后的 MuJoCo 数据生成脚本。"""

from openarm_control.config import DEFAULT_MUJOCO_GENERATE_DATA_CONFIG
from scripts.mujoco_generate_data import *  # noqa: F401,F403


if __name__ == "__main__":
    generate_fast_left_arm_10k_csv(config=DEFAULT_MUJOCO_GENERATE_DATA_CONFIG)

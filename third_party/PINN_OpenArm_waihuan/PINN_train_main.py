"""兼容入口：转发到分类后的 PINN 训练模块。"""

from openarm_control.config import DEFAULT_PINN_EVAL_CONFIG
from openarm_control.config import DEFAULT_PINN_TRAIN_CONFIG
from openarm_control.learning.PINN_train_main import *  # noqa: F401,F403


if __name__ == "__main__":
    train(config=DEFAULT_PINN_TRAIN_CONFIG)
    evaluate_and_plot_results(config=DEFAULT_PINN_EVAL_CONFIG)

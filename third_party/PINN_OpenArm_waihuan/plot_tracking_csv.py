"""兼容入口：转发到分类后的日志绘图脚本。"""

from openarm_control.config import DEFAULT_PLOT_TRACKING_CONFIG
from openarm_control.analysis.plot_tracking_csv import *  # noqa: F401,F403


if __name__ == "__main__":
    main(config=DEFAULT_PLOT_TRACKING_CONFIG)

"""抓取任务启动入口。

输入：
- 本文件中定义的 `config` 配置对象。

输出：
- 调用 `openarm_control.hover_runner.main` 执行主控制流程。
"""

from openarm_control.hover_runner import main
from openarm_control.config import build_hover_run_config


# 直接在这里改运行参数即可，不再依赖命令行参数解析器。
# 当前默认流程为“RRT 全局规划到上方抓取点 + MPPI 双模态局部规划”。
config = build_hover_run_config(
    headless=False,
)


if __name__ == "__main__":
    main(config=config)

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ============================================================================
# 碰撞数据类型模块
#
# 主要功能：
#   定义碰撞检测中复用的数据结构。
#
# 主要输入：
#   low       # np.ndarray(3,)，AABB 最小角点
#   high      # np.ndarray(3,)，AABB 最大角点
#   clearance # float，软安全距离
#   weight    # float，碰撞代价权重
#
# 主要输出：
#   BoxObstacle # 轴对齐盒障碍物对象
#
# 调用示例：
#   box = BoxObstacle(name="table", low=low, high=high, clearance=0.08, weight=220.0)
# ============================================================================


@dataclass
class BoxObstacle:
    name: str
    low: np.ndarray
    high: np.ndarray
    clearance: float = 0.08
    weight: float = 220.0

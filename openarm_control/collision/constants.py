from __future__ import annotations

# ============================================================================
# 碰撞参数常量模块
#
# 主要功能：
#   统一保存自碰撞、静态障碍物碰撞、路径安全检查的默认参数。
#
# 主要输入：
#   无运行时输入。本模块只提供常量。
#
# 主要输出：
#   SELF_COLLISION_PAIRS             # list[tuple[int, int]]，需要检查的左臂链节对
#   SELF_COLLISION_WEIGHT            # float，自碰撞代价权重
#   STATIC_COLLISION_WEIGHT          # float，静态障碍物碰撞代价权重
#   GUIDED_PATH_EDGE_STEP            # float，路径离散检查的关节步长
#   GUIDED_PATH_ALLOWED_PENALTY_RISE # float，引导路径相对起点允许的软代价上升量
#
# 调用示例：
#   metrics = checker.segment_collision_metrics(q_start, q_end, edge_step=GUIDED_PATH_EDGE_STEP)
# ============================================================================

SELF_COLLISION_PAIRS = [
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (2, 4),
    (2, 5),
    (2, 6),
    (3, 5),
    (3, 6),
    (4, 6),
]
COLLISION_POINT_SAMPLES_PER_SEGMENT = 4
BODY_RADIUS_SCALE = 0.42
MIN_BODY_RADIUS = 0.025
MAX_BODY_RADIUS = 0.09
STATIC_EXTRA_CLEARANCE = 0.025
SELF_EXTRA_CLEARANCE = 0.020
SELF_COLLISION_WEIGHT = 320.0
STATIC_COLLISION_WEIGHT = 260.0
GUIDED_PATH_EDGE_STEP = 0.025
GUIDED_PATH_ALLOWED_PENALTY_RISE = 0.20
GUIDED_PATH_NUMERIC_TOLERANCE = 0.02
GUIDED_PATH_STEP_SCALES = (1.0, 0.5, 0.25, 0.125)
GUIDED_PATH_MEAN_WEIGHT = 0.35
GUIDED_PATH_EXCESS_WEIGHT = 16.0

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openarm_control.grasp.constraints import DEFAULT_PREGRASP_OFFSET_M, DEFAULT_SCENE_DIR
from openarm_control.task_graph.grpc_execution_server import DEFAULT_M2T2_OUTPUT_DIR, build_server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动 OpenArm gRPC 动作执行服务端。")
    parser.add_argument("--host", default="127.0.0.1", help="gRPC 监听地址。")
    parser.add_argument("--port", type=int, default=50103, help="gRPC 监听端口。")
    parser.add_argument(
        "--scene-dir",
        type=Path,
        default=DEFAULT_SCENE_DIR,
        help="场景包目录。",
    )
    parser.add_argument("--base-scene", type=Path, default=None, help="可选基础 MuJoCo XML。")
    parser.add_argument("--tcp-pose", type=Path, default=None, help="可选 TCP 抓取位姿 .npy。")
    parser.add_argument("--tcp-pose-index", type=int, default=0, help="批量位姿文件中的 TCP 位姿索引。")
    parser.add_argument("--output-scene", type=Path, default=None, help="可选生成 XML 路径。")
    parser.add_argument(
        "--m2t2-output-dir",
        type=Path,
        default=DEFAULT_M2T2_OUTPUT_DIR,
        help="M2T2 服务端输出目录；未收到 Gateway 注入位姿时，默认读取其中的 selected_grasp_pose.json。",
    )
    parser.add_argument(
        "--pregrasp-offset",
        type=float,
        default=DEFAULT_PREGRASP_OFFSET_M,
        help="预抓取后退距离，单位 m。",
    )
    parser.add_argument("--viewer", action="store_true", help="打开实时 MuJoCo viewer。")
    parser.add_argument(
        "--predictor-mode",
        choices=("mujoco", "pinn"),
        default="pinn",
        help="MPPI/碰撞检查/IK 使用的预测模型。",
    )
    parser.add_argument(
        "--log-level",
        choices=("brief", "detail", "debug"),
        default="detail",
        help="服务端终端日志级别：brief 只显示动作结果，detail 显示客户端交互，debug 额外显示世界状态细节。",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_args = SimpleNamespace(
        scene_dir=args.scene_dir,
        base_scene=args.base_scene,
        tcp_pose=args.tcp_pose,
        tcp_pose_index=args.tcp_pose_index,
        output_scene=args.output_scene,
        pregrasp_offset=args.pregrasp_offset,
        viewer=args.viewer,
        predictor_mode=args.predictor_mode,
        log_level=args.log_level,
        m2t2_output_dir=args.m2t2_output_dir,
    )
    server = build_server(args=run_args, host=args.host, port=args.port)
    server.start()
    print(f"[服务端] OpenArm 动作执行服务端已启动：{args.host}:{args.port}")
    print(f"[服务端] 场景包目录：{Path(args.scene_dir).resolve()}")
    print(f"[服务端] M2T2 默认输出目录：{Path(args.m2t2_output_dir).resolve()}")
    print(f"[服务端] 预测模型：{args.predictor_mode}")
    print(f"[服务端] 日志级别：{args.log_level}")
    print("[服务端] 等待 OperationMap 客户端连接...")
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        print("[服务端] 收到中断信号，正在关闭 OpenArm 动作执行服务端。")
        server.stop(grace=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

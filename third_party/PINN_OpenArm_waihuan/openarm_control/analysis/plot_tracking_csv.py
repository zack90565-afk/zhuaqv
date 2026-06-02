"""运行日志可视化脚本。

输入:
- 外环与内环生成的 CSV 日志目录。
- 目标绘图输出目录。

输出:
- 关节跟踪、位姿误差、代价变化等诊断图像。
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import DEFAULT_PLOT_TRACKING_CONFIG
from ..config import PlotTrackingConfig


def find_latest_run_dir(result_dir: Path):
    result_dir = Path(result_dir)
    if not result_dir.exists():
        raise FileNotFoundError(f"Result directory does not exist: {result_dir}")

    candidates = []
    for path in result_dir.iterdir():
        if not path.is_dir():
            continue
        if path.name == "plot":
            continue
        if (path / "outer_loop.csv").exists() and (path / "inner_loop.csv").exists():
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(f"No run directory with CSV logs found under: {result_dir}")
    return max(candidates, key=lambda item: item.stat().st_mtime)


def read_csv_rows(csv_path: Path):
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"CSV contains no data rows: {csv_path}")
    return rows


def column_to_float_array(rows, column_name):
    values = []
    for row in rows:
        value = row[column_name]
        if value == "":
            values.append(np.nan)
        else:
            values.append(float(value))
    return np.asarray(values, dtype=np.float64)


def build_joint_series(rows, prefix):
    return np.stack(
        [column_to_float_array(rows, f"{prefix}_{joint_idx}") for joint_idx in range(1, 8)],
        axis=0,
    )


def quaternion_series_to_euler_deg(qw, qx, qy, qz):
    qw = np.asarray(qw, dtype=np.float64)
    qx = np.asarray(qx, dtype=np.float64)
    qy = np.asarray(qy, dtype=np.float64)
    qz = np.asarray(qz, dtype=np.float64)

    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    euler_rad = np.stack([roll, pitch, yaw], axis=0)
    euler_rad = np.unwrap(euler_rad, axis=1)
    return np.degrees(euler_rad)


def plot_joint_tracking(time_values, commanded, actual, title, y_label, commanded_label, actual_label, save_path: Path):
    fig, axes = plt.subplots(4, 2, figsize=(16, 14), sharex=True)
    axes = axes.flatten()

    for joint_idx in range(7):
        axis = axes[joint_idx]
        axis.plot(time_values, commanded[joint_idx], linewidth=1.4, label=commanded_label)
        axis.plot(time_values, actual[joint_idx], linewidth=1.2, label=actual_label)
        axis.set_title(f"Joint {joint_idx + 1}")
        axis.set_ylabel(y_label)
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best", fontsize=8)

    axes[7].axis("off")
    axes[6].set_xlabel("Time [s]")
    axes[5].set_xlabel("Time [s]")
    fig.suptitle(title)
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.97])
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_outer_pose_and_cost(
    time_values,
    tcp_pos,
    target_pos,
    tcp_euler_deg,
    target_euler_deg,
    pos_err,
    ori_err_deg,
    tracking_cost,
    action_smooth_cost,
    collision_safety_cost,
    total_cost,
    save_path: Path,
):
    fig, axes = plt.subplots(4, 2, figsize=(16, 14), sharex=True)
    axes = axes.flatten()

    labels = ["X [m]", "Y [m]", "Z [m]"]
    for axis_idx in range(3):
        axis = axes[axis_idx]
        axis.plot(time_values, tcp_pos[axis_idx], linewidth=1.4, label="tcp")
        axis.plot(time_values, target_pos[axis_idx], linewidth=1.2, linestyle="--", label="target")
        axis.set_title(f"TCP Position {labels[axis_idx].split()[0]}")
        axis.set_ylabel(labels[axis_idx])
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best", fontsize=8)

    angle_names = ["Roll", "Pitch", "Yaw"]
    for angle_idx in range(3):
        axis = axes[3 + angle_idx]
        axis.plot(time_values, tcp_euler_deg[angle_idx], linewidth=1.4, label="tcp")
        axis.plot(time_values, target_euler_deg[angle_idx], linewidth=1.2, linestyle="--", label="target")
        axis.set_title(f"TCP {angle_names[angle_idx]}")
        axis.set_ylabel("Angle [deg]")
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best", fontsize=8)

    cost_axis = axes[6]
    cost_axis.plot(time_values, tracking_cost, linewidth=1.3, label="tracking_cost")
    cost_axis.plot(time_values, action_smooth_cost, linewidth=1.1, label="action_smooth_cost")
    cost_axis.plot(time_values, collision_safety_cost, linewidth=1.1, label="collision_safety_cost")
    cost_axis.plot(time_values, total_cost, linewidth=1.4, label="total_cost")
    cost_axis.set_title("Cost Evolution")
    cost_axis.set_ylabel("Cost")
    cost_axis.grid(True, alpha=0.25)
    cost_axis.legend(loc="best", fontsize=8)

    err_axis = axes[7]
    err_axis.plot(time_values, pos_err, linewidth=1.4, label="pos_err")
    err_axis.plot(time_values, ori_err_deg, linewidth=1.2, label="ori_err_deg")
    err_axis.set_title("Tracking Error")
    err_axis.set_ylabel("Error")
    err_axis.grid(True, alpha=0.25)
    err_axis.legend(loc="best", fontsize=8)

    axes[6].set_xlabel("Time [s]")
    axes[7].set_xlabel("Time [s]")
    fig.suptitle("Outer Loop Tracking: TCP Pose and Cost")
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.97])
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def generate_tracking_plots(run_dir: Path, plot_dir: Path | None = None):
    """从运行日志生成诊断图。

    输入:
    - 运行目录和目标输出目录。

    输出:
    - 关节跟踪、位姿误差和代价曲线图片。
    """

    run_dir = Path(run_dir).resolve()
    outer_rows = read_csv_rows(run_dir / "outer_loop.csv")
    inner_rows = read_csv_rows(run_dir / "inner_loop.csv")

    plot_dir = DEFAULT_PLOT_TRACKING_CONFIG.plot_dir if plot_dir is None else plot_dir
    plot_base_dir = Path(plot_dir).resolve()
    plot_base_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = plot_base_dir / timestamp
    output_dir.mkdir(parents=True, exist_ok=False)

    outer_time = column_to_float_array(outer_rows, "sim_time")
    tcp_pos = np.stack(
        [
            column_to_float_array(outer_rows, "tcp_x"),
            column_to_float_array(outer_rows, "tcp_y"),
            column_to_float_array(outer_rows, "tcp_z"),
        ],
        axis=0,
    )
    target_pos = np.stack(
        [
            column_to_float_array(outer_rows, "target_x"),
            column_to_float_array(outer_rows, "target_y"),
            column_to_float_array(outer_rows, "target_z"),
        ],
        axis=0,
    )
    tcp_euler_deg = quaternion_series_to_euler_deg(
        column_to_float_array(outer_rows, "tcp_qw"),
        column_to_float_array(outer_rows, "tcp_qx"),
        column_to_float_array(outer_rows, "tcp_qy"),
        column_to_float_array(outer_rows, "tcp_qz"),
    )
    target_euler_deg = quaternion_series_to_euler_deg(
        column_to_float_array(outer_rows, "target_qw"),
        column_to_float_array(outer_rows, "target_qx"),
        column_to_float_array(outer_rows, "target_qy"),
        column_to_float_array(outer_rows, "target_qz"),
    )
    plot_outer_pose_and_cost(
        time_values=outer_time,
        tcp_pos=tcp_pos,
        target_pos=target_pos,
        tcp_euler_deg=tcp_euler_deg,
        target_euler_deg=target_euler_deg,
        pos_err=column_to_float_array(outer_rows, "pos_err"),
        ori_err_deg=column_to_float_array(outer_rows, "ori_err_deg"),
        tracking_cost=column_to_float_array(outer_rows, "tracking_cost"),
        action_smooth_cost=column_to_float_array(outer_rows, "action_smooth_cost"),
        collision_safety_cost=column_to_float_array(outer_rows, "collision_safety_cost"),
        total_cost=column_to_float_array(outer_rows, "total_cost"),
        save_path=output_dir / "outer_loop_tcp_tracking.png",
    )

    inner_time = column_to_float_array(inner_rows, "sim_time")
    inner_q_ref = build_joint_series(inner_rows, "q_ref")
    inner_q_actual = build_joint_series(inner_rows, "q_actual")
    plot_joint_tracking(
        time_values=inner_time,
        commanded=inner_q_ref,
        actual=inner_q_actual,
        title="Inner Loop Tracking: q_ref vs q_actual",
        y_label="Joint Angle [rad]",
        commanded_label="q_ref",
        actual_label="q_actual",
        save_path=output_dir / "inner_loop_tracking.png",
    )

    return output_dir


def main(config: PlotTrackingConfig | None = None):
    """按统一配置生成运行日志图像。

    输入:
    - `config`：绘图配置；为空时使用默认绘图配置。

    输出:
    - 在终端打印本次绘图的输入目录与输出目录。
    """

    config = DEFAULT_PLOT_TRACKING_CONFIG if config is None else config
    run_dir = config.run_dir.resolve() if config.run_dir is not None else find_latest_run_dir(config.result_dir).resolve()
    plot_dir = generate_tracking_plots(run_dir=run_dir, plot_dir=config.plot_dir)

    print(f"plot_run_dir={run_dir}")
    print(f"plot_output_dir={plot_dir}")
    print(f"outer_plot={plot_dir / 'outer_loop_tcp_tracking.png'}")
    print(f"inner_plot={plot_dir / 'inner_loop_tracking.png'}")


if __name__ == "__main__":
    main()

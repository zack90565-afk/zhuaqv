from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MPL_CONFIG_DIR = _PROJECT_ROOT / ".cache" / "matplotlib"
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_CONFIG_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


_PREGRASP_COLOR = "#d8ecff"


def generate_mppi_tracking_plot(csv_path: Path, output_path: Path | None = None) -> Path:
    csv_path = Path(csv_path).resolve()
    output_path = (
        csv_path.with_name(f"{csv_path.stem}_tracking_metrics.png")
        if output_path is None
        else Path(output_path).resolve()
    )
    rows = _select_pregrasp_rows(_read_csv_rows(csv_path))
    sim_time = _column_to_float(rows, "sim_time")
    sim_time = sim_time - sim_time[0]
    pos_err = _column_to_float(rows, "pos_err")
    ori_err_deg = _column_to_float(rows, "ori_err_deg")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    for axis in axes:
        axis.axvspan(float(sim_time[0]), float(sim_time[-1]), color=_PREGRASP_COLOR, alpha=0.18, linewidth=0.0)

    axes[0].plot(sim_time, pos_err, linewidth=1.8, color="#0f766e", label="pos_err")
    axes[0].set_ylabel("Pos Err [m]")
    axes[0].set_title("Initial To Pregrasp Position Error")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best")

    axes[1].plot(sim_time, ori_err_deg, linewidth=1.8, color="#135ba1", label="ori_err_deg")
    axes[1].set_ylabel("Ori Err [deg]")
    axes[1].set_xlabel("Pregrasp Time [s]")
    axes[1].set_title("Initial To Pregrasp Orientation Error")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="best")

    fig.suptitle(f"Initial To Pregrasp Tracking Errors\n{csv_path.stem}")
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def generate_pregrasp_cost_plot(csv_path: Path, output_path: Path | None = None) -> Path:
    csv_path = Path(csv_path).resolve()
    output_path = (
        csv_path.with_name(f"{csv_path.stem}_pregrasp_cost.png")
        if output_path is None
        else Path(output_path).resolve()
    )
    rows = _select_pregrasp_rows(_read_csv_rows(csv_path))
    sim_time = _column_to_float(rows, "sim_time")
    sim_time = sim_time - sim_time[0]
    best_cost = _column_to_float(rows, "best_cost")
    mean_cost = _column_to_float(rows, "mean_cost")
    tracking_cost = _column_to_float(rows, "tracking_cost")
    action_smooth_cost = _column_to_float(rows, "action_smooth_cost")
    collision_safety_cost = _column_to_float(rows, "collision_safety_cost")
    total_cost = _column_to_float(rows, "total_cost")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    for axis in axes:
        axis.axvspan(float(sim_time[0]), float(sim_time[-1]), color=_PREGRASP_COLOR, alpha=0.18, linewidth=0.0)

    axes[0].plot(sim_time, best_cost, linewidth=1.8, color="#e07a00", label="best_cost")
    axes[0].plot(sim_time, mean_cost, linewidth=1.6, color="#7b4ea3", label="mean_cost")
    axes[0].set_ylabel("Cost")
    axes[0].set_title("Initial To Pregrasp MPPI Summary Cost")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="best")

    axes[1].plot(sim_time, tracking_cost, linewidth=1.7, color="#0f766e", label="tracking_cost")
    axes[1].plot(sim_time, action_smooth_cost, linewidth=1.4, color="#d97706", label="action_smooth_cost")
    axes[1].plot(
        sim_time,
        collision_safety_cost,
        linewidth=1.4,
        color="#b91c1c",
        label="collision_safety_cost",
    )
    axes[1].plot(sim_time, total_cost, linewidth=1.9, color="#111827", label="total_cost")
    axes[1].set_ylabel("Cost")
    axes[1].set_xlabel("Pregrasp Time [s]")
    axes[1].set_title("Initial To Pregrasp MPPI Cost Components")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="best")

    if not np.any(np.isfinite(best_cost)) and not np.any(np.isfinite(total_cost)):
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "no_mppi_cost_samples",
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                color="#6b7280",
            )

    fig.suptitle(f"Initial To Pregrasp MPPI Cost\n{csv_path.stem}")
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"CSV contains no data rows: {csv_path}")
    return rows


def _column_to_float(rows: list[dict[str, str]], name: str) -> np.ndarray:
    values: list[float] = []
    for row in rows:
        raw = row[name].strip()
        values.append(float(raw) if raw else float("nan"))
    return np.asarray(values, dtype=np.float64)


def _select_pregrasp_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    pregrasp_rows: list[dict[str, str]] = []
    for row in rows:
        if row["phase_name"] != "pregrasp_align":
            break
        pregrasp_rows.append(row)
    if not pregrasp_rows:
        raise ValueError("CSV does not contain any pregrasp_align samples.")
    return pregrasp_rows

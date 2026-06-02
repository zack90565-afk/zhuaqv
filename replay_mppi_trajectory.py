from __future__ import annotations

import sys
from pathlib import Path
import argparse

import numpy as np

from openarm_control.config import DEFAULT_PREGRASP_MPPI_CONFIG
from openarm_control.trajectory_recording import find_latest_trajectory, replay_trajectory


DEFAULT_REPLAY_SPEED_MULTIPLIER = 10.0


def main():
    parser = argparse.ArgumentParser(description="Replay a recorded MPPI trajectory in MuJoCo viewer.")
    parser.add_argument("trajectory_path", nargs="?", type=Path, help="Trajectory .npz path. Defaults to latest recording.")
    parser.add_argument("--scene-path", type=Path, default=None, help="Override scene XML path recorded inside the trajectory.")
    parser.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_REPLAY_SPEED_MULTIPLIER,
        help=f"Replay speed multiplier. Defaults to {DEFAULT_REPLAY_SPEED_MULTIPLIER:.1f}x.",
    )
    parser.add_argument(
        "--render-fps",
        type=float,
        default=60.0,
        help="Target viewer render FPS after frame skipping. Defaults to 60.",
    )
    parser.add_argument(
        "--hide-body",
        action="append",
        default=[],
        help="Hide a MuJoCo body subtree during replay. Can be passed multiple times.",
    )
    parser.add_argument(
        "--hide-target-poses",
        action="store_true",
        help="Hide grasp/pregrasp/place/preplace target pose visualizations during replay.",
    )
    args = parser.parse_args()

    if args.trajectory_path is not None:
        trajectory_path = args.trajectory_path.resolve()
    else:
        trajectory_path = find_latest_trajectory(DEFAULT_PREGRASP_MPPI_CONFIG.trajectory_dir)
        if trajectory_path is None:
            raise FileNotFoundError(
                f"No trajectory recordings found in {DEFAULT_PREGRASP_MPPI_CONFIG.trajectory_dir}"
            )
    payload = np.load(trajectory_path)
    recorded_playback_fps = float(payload["playback_fps"].item())
    print(f"replay_trajectory_path={trajectory_path}")
    if args.scene_path is not None:
        print(f"replay_scene_override={args.scene_path.resolve()}")
    print(f"replay_speed_multiplier={args.speed:.1f}x")
    print(f"replay_render_fps={args.render_fps:.1f}")
    print(f"recorded_playback_fps={recorded_playback_fps:.2f}")
    if args.hide_body:
        print(f"replay_hide_body={','.join(args.hide_body)}")
    if args.hide_target_poses:
        print("replay_hide_target_poses=true")
    replay_trajectory(
        trajectory_path,
        scene_path=args.scene_path,
        playback_fps=recorded_playback_fps,
        speed_multiplier=args.speed,
        render_fps=args.render_fps,
        hide_body_names=tuple(args.hide_body),
        hide_target_poses=bool(args.hide_target_poses),
    )


if __name__ == "__main__":
    main()

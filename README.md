# OpenArm Pick-and-Place

MuJoCo/OpenArm pick-and-place experiments with PINN/MPPI control, multi-object task sequencing, trajectory recording, and replay tools.

## Repository Layout

- `openarm_control/`: core control, planning, task-state-machine, collision, solver, and recording code.
- `run_eight_object_pick_place.py`: continuous multi-object pick-and-place entry point.
- `run_mug_grasp.py`, `run_two_object_pick_place.py`: older/smaller scenario entry points kept for regression.
- `replay_mppi_trajectory.py`: trajectory replay utility.
- `scenes/`: MuJoCo scene bundles and reusable XML assets.
- `generated_place_poses_ypos10cm_scene_xneg5cm_grasp_xneg15cm_yneg3cm/`: current canonical 8-object task JSON and pose assets.
- `best_tcp_poses_contact_center/`: grasp TCP pose assets used by current tasks.
- `third_party/PINN_OpenArm_waihuan/`: external PINN/OpenArm dependency, tracked as a Git submodule.
- `trajectory_recordings/`: local simulation outputs, intentionally ignored by Git.

## Environment

Clone with submodules so the PINN/OpenArm dependency is available:

```powershell
git clone --recurse-submodules https://github.com/zack90565-afk/zhuaqv.git
cd zhuaqv
```

If you already cloned without submodules:

```powershell
git submodule update --init --recursive
```

Use the existing Conda environment:

```powershell
conda activate pinn_openarm
```

If recreating the environment, start from:

```powershell
conda env update -n pinn_openarm -f third_party\PINN_OpenArm_waihuan\environment.yml
```

Some local machines may also need project-specific Python packages already installed in the current `pinn_openarm` environment.

## Common Commands

Prepare and validate the current 8-object task without running simulation:

```powershell
& 'E:\anaconda3\envs\pinn_openarm\python.exe' -u 'run_eight_object_pick_place.py' --prepare-only
```

Run the current 8-object simulation:

```powershell
& 'E:\anaconda3\envs\pinn_openarm\python.exe' -u 'run_eight_object_pick_place.py'
```

Run while skipping one object:

```powershell
& 'E:\anaconda3\envs\pinn_openarm\python.exe' -u 'run_eight_object_pick_place.py' --skip-object stacking_bear
```

Replay the latest trajectory:

```powershell
& 'E:\anaconda3\envs\pinn_openarm\python.exe' -u 'replay_mppi_trajectory.py' --speed 2 --render-fps 60
```

Replay while hiding selected bodies and target-pose axes:

```powershell
& 'E:\anaconda3\envs\pinn_openarm\python.exe' -u 'replay_mppi_trajectory.py' '<trajectory.npz>' --speed 2 --render-fps 60 --hide-body stacking_bear --hide-body dino_5 --hide-body grandfather_doll --hide-target-poses
```

## Collaboration Workflow

Use branches and Pull Requests. Avoid direct commits to `main`.

```powershell
git checkout -b feature/my-change
git add <files>
git commit -m "describe change"
git push -u origin feature/my-change
```

Open a Pull Request on GitHub, request review, then merge after tests or simulation checks pass.

## What Not To Commit

The repository intentionally ignores:

- `trajectory_recordings/`, tracking plots, CSV/NPZ runtime outputs.
- `exports/`, archives, screenshots, logs, and MuJoCo diagnostic dumps.
- Python caches and local IDE files.
- Large checkpoints or model weights unless explicitly added via Git LFS.

If a large artifact is required for a result, share it through GitHub Releases, Git LFS, or external storage, and document the download path in `docs/`.

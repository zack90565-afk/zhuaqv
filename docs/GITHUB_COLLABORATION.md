# GitHub Collaboration Guide

## One-Time Setup

1. Create a GitHub repository.
2. Add the remote:

```powershell
git remote add origin https://github.com/<org-or-user>/<repo>.git
```

3. Push the main branch:

```powershell
git push -u origin main
```

## Daily Workflow

Update your local repository:

```powershell
git checkout main
git pull --ff-only
git submodule update --init --recursive
```

Create a task branch:

```powershell
git checkout -b fix/descent-grasp
```

Commit only relevant files:

```powershell
git status
git add openarm_control/grasp/pipeline.py run_eight_object_pick_place.py
git commit -m "fix descent grasp target update"
git push -u origin fix/descent-grasp
```

Open a Pull Request and ask another teammate to review.

## Review Checklist

- The change does not commit local cache, trajectory recordings, exports, or temporary pose candidates.
- `python -m py_compile` passes for touched Python files.
- For task/pose changes, `run_eight_object_pick_place.py --prepare-only` passes.
- Simulation/replay commands are included in the PR description when behavior changes.
- Large artifacts are shared outside normal Git or through Git LFS.
- `third_party/PINN_OpenArm_waihuan` stays as a submodule; do not copy its generated results into the main repository.

## Large Files

Normal Git is not suitable for large trajectories, model weights, or exported packages. Use one of:

- GitHub Releases for packaged snapshots.
- Git LFS for required binary assets.
- Shared storage for large experiment outputs.

Recommended Git LFS patterns if needed:

```powershell
git lfs install
git lfs track "*.npy"
git lfs track "*.ckpt"
git add .gitattributes
git commit -m "configure git lfs"
```

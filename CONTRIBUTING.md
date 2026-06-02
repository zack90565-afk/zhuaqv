# Contributing

## Branches

Create a branch for each change. Do not commit directly to `main`.

```powershell
git checkout main
git pull --ff-only
git checkout -b feature/my-change
```

## Before Commit

Check what will be committed:

```powershell
git status
git diff --stat
```

Do not commit trajectory recordings, exports, cache files, temporary pose candidates, or local datasets.

For Python changes, run:

```powershell
& 'E:\anaconda3\envs\pinn_openarm\python.exe' -m py_compile <changed files>
```

For 8-object task or pose changes, run:

```powershell
& 'E:\anaconda3\envs\pinn_openarm\python.exe' -u 'run_eight_object_pick_place.py' --prepare-only
```

## Pull Requests

Every PR should include:

- What changed.
- Why it changed.
- Commands used for validation.
- Any trajectory/replay command if behavior changed.
- Whether large artifacts are required and where to get them.


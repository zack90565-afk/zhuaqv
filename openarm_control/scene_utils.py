from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np


def load_model_from_path(scene_path: Path):
    scene_path = Path(scene_path).resolve()
    return mujoco.MjModel.from_xml_path(str(scene_path))


def get_body_transform(model, data, body_name: str) -> np.ndarray:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"MuJoCo model is missing body '{body_name}'.")
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = data.xmat[body_id].reshape(3, 3)
    transform[:3, 3] = data.xpos[body_id]
    return transform


def get_named_body_transform(scene_path: Path, body_name: str) -> np.ndarray:
    model = load_model_from_path(scene_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return get_body_transform(model, data, body_name)


def get_target_transform(scene_path: Path, target_body_name: str = "pregrasp_target_pose") -> np.ndarray:
    return get_named_body_transform(scene_path, target_body_name)

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


CAMERAS = (
    "object_table_front_camera",
    "object_table_back_camera",
    "object_table_left_camera",
    "object_table_right_camera",
)

OBJECT_LABELS = {
    "cole_hardware_mug": ("obj_1", 101),
    "ramekin_deep_colors": ("obj_2", 102),
    "dino_5": ("obj_3", 103),
    "philips_sonicare_box": ("obj_4", 104),
    "granimals_wagon": ("obj_5", 105),
    "stacking_bear": ("obj_6", 106),
    "talking_thomas": ("obj_7", 107),
    "grandfather_doll": ("obj_8", 108),
}

ENV_LABEL_MAP = {
    "ground": 0,
    "table": 2,
    "robot": 3,
}


def write_rgb(path: Path, rgb: np.ndarray) -> None:
    try:
        import imageio.v3 as iio

        iio.imwrite(path, rgb)
        if path.exists():
            return
    except ModuleNotFoundError:
        pass

    try:
        from PIL import Image

        Image.fromarray(rgb).save(path)
        if path.exists():
            return
    except ModuleNotFoundError:
        pass

    try:
        import matplotlib.pyplot as plt

        plt.imsave(path, rgb)
        if path.exists():
            return
    except ModuleNotFoundError:
        pass

    try:
        import mujoco

        mujoco.mj_saveImage(np.ascontiguousarray(rgb), rgb.shape[1], rgb.shape[0], str(path))
        if path.exists():
            return
    except (AttributeError, TypeError):
        pass

    ppm_path = path.with_suffix(".ppm")
    h, w, _ = rgb.shape
    with ppm_path.open("wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        f.write(np.ascontiguousarray(rgb).tobytes())


def build_geom_label_lookup(model) -> tuple[np.ndarray, dict[str, int]]:
    labels = np.zeros(model.ngeom, dtype=np.int32)
    label_map = dict(ENV_LABEL_MAP)

    for geom_id in range(model.ngeom):
        name = model.geom(geom_id).name
        body_name = model.body(model.geom_bodyid[geom_id]).name

        if name.startswith("floor_"):
            labels[geom_id] = label_map["ground"]
        elif "table" in name or name.startswith("class_zone_"):
            labels[geom_id] = label_map["table"]
        elif body_name.startswith("openarm_") or name == "robot_base_pedestal":
            labels[geom_id] = label_map["robot"]

        for body_prefix, (label_name, label_id) in OBJECT_LABELS.items():
            label_map[label_name] = label_id
            if body_name == body_prefix or name.startswith(f"{body_prefix}_"):
                labels[geom_id] = label_id
                break

    return labels, label_map


def segmentation_to_labels(seg: np.ndarray, geom_labels: np.ndarray) -> np.ndarray:
    geom_ids = seg[..., 0].astype(np.int64)
    labels = np.zeros(geom_ids.shape, dtype=np.int32)
    valid = (geom_ids >= 0) & (geom_ids < len(geom_labels))
    labels[valid] = geom_labels[geom_ids[valid]]
    return labels


def clean_output(output: Path) -> None:
    patterns = (
        "object_table_*_rgb.png",
        "object_table_*_rgb.ppm",
        "object_table_*_depth.npy",
        "object_table_*_params.npz",
        "object_table_*_pointcloud.ply",
        "meta_data.pkl",
    )
    for pattern in patterns:
        for path in output.glob(pattern):
            path.unlink()


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray, labels: np.ndarray) -> None:
    valid = np.isfinite(points).all(axis=-1)
    pts = points[valid].reshape(-1, 3)
    rgb = colors[valid].reshape(-1, 3)
    lbl = labels[valid].reshape(-1)

    with path.open("w", encoding="ascii") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("property int label\n")
        f.write("end_header\n")
        for p, c, label in zip(pts, rgb, lbl):
            f.write(
                f"{p[0]:.7f} {p[1]:.7f} {p[2]:.7f} "
                f"{int(c[0])} {int(c[1])} {int(c[2])} {int(label)}\n"
            )


def depth_to_points(model, data, renderer, depth: np.ndarray, camera_name: str) -> np.ndarray:
    camera_id = model.camera(camera_name).id
    cam_xpos = data.cam_xpos[camera_id].copy()
    cam_xmat = data.cam_xmat[camera_id].reshape(3, 3).copy()

    height, width = depth.shape
    fovy = np.deg2rad(model.cam_fovy[camera_id])
    fy = 0.5 * height / np.tan(0.5 * fovy)
    fx = fy
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5

    u, v = np.meshgrid(np.arange(width), np.arange(height))
    z = depth
    x = (u - cx) * z / fx
    y = -(v - cy) * z / fy

    # MuJoCo/OpenGL camera looks along local -Z.
    points_cam = np.stack([x, y, -z], axis=-1)
    points_world = cam_xpos + points_cam @ cam_xmat.T
    points_world[z <= 0] = np.nan
    return points_world


def camera_pose(model, data, camera_name: str) -> np.ndarray:
    camera_id = model.camera(camera_name).id
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = data.cam_xmat[camera_id].reshape(3, 3)
    pose[:3, 3] = data.cam_xpos[camera_id]
    return pose


def camera_intrinsics(model, camera_name: str, width: int, height: int) -> np.ndarray:
    camera_id = model.camera(camera_name).id
    fovy = np.deg2rad(model.cam_fovy[camera_id])
    fy = 0.5 * height / np.tan(0.5 * fovy)
    fx = fy
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def parse_bounds(text: str) -> np.ndarray:
    values = np.array([float(v) for v in text.split(",")], dtype=np.float32)
    if values.shape != (6,):
        raise ValueError("--bounds must contain 6 comma-separated values: xmin,ymin,zmin,xmax,ymax,zmax")
    return values


def apply_bounds(points: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    return (
        (points[:, 0] >= bounds[0])
        & (points[:, 1] >= bounds[1])
        & (points[:, 2] >= bounds[2])
        & (points[:, 0] <= bounds[3])
        & (points[:, 1] <= bounds[4])
        & (points[:, 2] <= bounds[5])
    )


def export(scene: Path, output: Path, width: int, height: int, bounds: np.ndarray) -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom_labels, label_map = build_geom_label_lookup(model)

    output.mkdir(parents=True, exist_ok=True)
    clean_output(output)
    fused_xyz = []
    fused_rgb = []
    fused_label = []
    depth_by_camera = {}

    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for camera in CAMERAS:
            renderer.update_scene(data, camera=camera)
            rgb = renderer.render()

            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=camera)
            depth = renderer.render()
            renderer.disable_depth_rendering()
            depth_by_camera[camera] = depth.astype(np.float32)
            np.save(output / f"{camera}_depth.npy", depth_by_camera[camera])
            np.savez(
                output / f"{camera}_params.npz",
                intrinsics=camera_intrinsics(model, camera, width, height),
                camera_pose=camera_pose(model, data, camera),
            )

            points = depth_to_points(model, data, renderer, depth, camera)

            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=camera)
            seg = renderer.render()
            renderer.disable_segmentation_rendering()
            labels = segmentation_to_labels(seg, geom_labels)

            write_rgb(output / f"{camera}_rgb.png", rgb)
            in_bounds = apply_bounds(points.reshape(-1, 3), bounds).reshape(points.shape[:2])
            valid_points = np.where(in_bounds[..., None], points, np.nan)
            write_ply(output / f"{camera}_pointcloud.ply", valid_points, rgb, labels)

            valid = np.isfinite(valid_points).all(axis=-1)
            fused_xyz.append(valid_points[valid].astype(np.float32))
            fused_rgb.append(rgb[valid].astype(np.uint8))
            fused_label.append(labels[valid].astype(np.int32))

    xyz = np.concatenate(fused_xyz, axis=0)
    rgb = np.concatenate(fused_rgb, axis=0)
    labels = np.concatenate(fused_label, axis=0)
    metadata = {
        "fused_xyz": xyz,
        "fused_rgb": rgb,
        "fused_label": labels,
        "label_map": label_map,
        "depth_by_camera": depth_by_camera,
        "camera_poses": {camera: camera_pose(model, data, camera) for camera in CAMERAS},
        "scene_bounds": [float(v) for v in bounds],
        "intrinsics_by_camera": {camera: camera_intrinsics(model, camera, width, height) for camera in CAMERAS},
    }
    with (output / "meta_data.pkl").open("wb") as f:
        pickle.dump(metadata, f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path, default=Path(__file__).with_name("openarm_left_table_scene.xml"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "output")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--bounds",
        default="-1.2,-0.8,0.0,0.8,1.2,1.4",
        help="Workspace crop as xmin,ymin,zmin,xmax,ymax,zmax.",
    )
    args = parser.parse_args()
    export(args.scene, args.output, args.width, args.height, parse_bounds(args.bounds))


if __name__ == "__main__":
    main()

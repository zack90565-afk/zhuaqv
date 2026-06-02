# OpenArm Left Grasp Scene Package

This package is self-contained. Copy this whole directory into another project and load:

```powershell
python v1/export_camera_outputs.py --scene v1/openarm_left_table_scene.xml --output output
```

Main files:

- `v1/openarm_left_table_scene.xml`: grasp scene with 8 objects.
- `v1/openarm_left_table_scene_empty.xml`: same scene without the 8 grasp objects.
- `v1/openarm_bimanual_rotated.xml`: included robot model.
- `v1/meshes/`: OpenArm robot meshes.
- Object asset folders at package root: mesh and texture assets for the 8 grasp objects.

The XML paths are relative to this package layout. Keep the `v1/` folder and object asset folders in the same parent directory.

Python export dependencies:

- `mujoco`
- `numpy`
- one image writer: `Pillow`, `imageio`, or `matplotlib`

The export script writes RGB images, depth arrays, point arrays, and PLY point clouds for:

- `object_table_front_camera`
- `object_table_back_camera`
- `object_table_left_camera`
- `object_table_right_camera`

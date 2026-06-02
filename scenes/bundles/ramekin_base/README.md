# scenes/bundles/ramekin_base

这个目录是 ramekin 桌面抓取场景包，包含可直接加载的 MuJoCo XML 和该场景依赖的资源文件。

使用方式:

```bash
mjpython openarm_tabletop_ramekin_scene.xml
```

或在代码里直接加载:

```python
model = mujoco.MjModel.from_xml_path("openarm_tabletop_ramekin_scene.xml")
```

目录说明:

- `openarm_tabletop_ramekin_scene.xml`: 已改成只依赖当前目录内相对路径的场景文件
- `assets/`: 该场景实际使用到的 OpenArm 网格、ramekin 网格和纹理子集

可视化 `obj0` 对应的 TCP 跟踪位姿和预抓取位姿:

```bash
python scripts/generate_center_pose_scene.py
```

默认会读取仓库根目录下的
`datasets/m2t2_ramekin_scaled70/object_00_center_poses.csv`，
取 `obj0` 的最高置信度位姿作为 TCP target，并沿 `obj0` 局部 `-Z` 方向后退 `5 cm` 生成 pregrasp target，输出:

```bash
scenes/bundles/ramekin_base/openarm_tabletop_ramekin_scene_tcp_targets.xml
```

当前固定使用的轴约定是:

- `obj0 +Z`: 夹爪接近方向，指向物体
- `obj0 X`: 合爪方向
- `obj0 -Z`: 远离物体方向，用于构造预抓取点

生成后的 XML 中会新增固定的 `tcp_target_pose` 和 `pregrasp_target_pose` body。
每个 body 包含:

- 一个黄色原点球，表示中心点三维坐标
- 红/绿/蓝三根坐标轴，分别表示该位姿的 X/Y/Z 轴

默认会把这些可视化 geom 放到 `group=0`，避免在 viewer 中因为高编号 group 被隐藏而看不见。

查看生成结果:

```bash
mjpython scenes/bundles/ramekin_base/openarm_tabletop_ramekin_scene_tcp_targets.xml
```

如需自定义输入输出路径:

```bash
python scripts/generate_center_pose_scene.py \
  --base-scene scenes/bundles/ramekin_base/openarm_tabletop_ramekin_scene.xml \
  --pose-dir datasets/m2t2_ramekin_scaled70 \
  --tcp-object-id 0 \
  --pregrasp-offset 0.05 \
  --output scenes/bundles/ramekin_base/custom_scene.xml
```

重新生成:

```bash
python scripts/bundle_scene_assets.py \
  scenes/bundles/ramekin_base/openarm_tabletop_ramekin_scene.xml \
  scenes/bundles/ramekin_base
```

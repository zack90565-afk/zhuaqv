# Mug Physical Grasp Success 2026-05-11

## 结果

- 纯接触摩擦抓取，没有启用 `attach_body_after_grasp_name`
- `lift_mug_delta_z ~= 0.027 m`
- `lift_tcp_delta_z ~= 0.062 m`
- `final_hand_object_contacts = 6`
- `final_table_contacts = 0`

## 场景

```text
scenes/bundles/mug_physical_grasp/openarm_tabletop_mug_scene_pregrasp_ik_preview.xml
```

## 回放

轨迹文件内部记录的是整理目录前的旧绝对路径。目录整理后回放时应显式传入当前场景：

```bash
python replay_mppi_trajectory.py \
  experiments/mug/successful_physical_grasp_20260511/trajectory.npz \
  --scene-path scenes/bundles/mug_physical_grasp/openarm_tabletop_mug_scene_pregrasp_ik_preview.xml
```

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from openarm_control.config import CollisionTuning, PoseSolverTuning, RolloutCostTuning
from openarm_control.collision.joint_space_checker import JointSpaceCollisionChecker
from openarm_control.collision.scene_obstacles import (
    collect_body_collision_radii,
    collect_geom_collision_radii,
    collect_scene_object_obstacles,
    collect_static_robot_obstacles,
    collect_tcp_attached_collision_samples,
    extract_scene_box_obstacles,
)
from openarm_control.costs.rollout_cost import build_pose_alignment_cost_evaluator
from openarm_control.learning.mujoco_predictor import MuJoCoPredictor
from openarm_control.math.pose import orientation_error, transform_to_pos_rot6d
from openarm_control.optimizers.mppi import MPPIController
from openarm_control.robot.openarm_constants import (
    LEFT_JOINT_NAMES,
    LEFT_ROOT_BODY_NAME,
    LEFT_TCP_BODY_NAME,
    LEFT_BODY_NAMES,
    ROBOT_BASE_BODY_NAME,
    TCP_ATTACHED_COLLISION_GEOM_NAMES,
)
from openarm_control.robot.openarm_state import current_left_q, set_left_arm_configuration
from openarm_control.scene_utils import get_body_transform, load_model_from_path
from openarm_control.solvers.ik import solve_local_pose_goal_joint
from openarm_control.solvers.joint_target_search import score_joint_target_candidate, solve_target_joint_multistart
from openarm_control.solvers.mujoco_ik import solve_model_pose_goal_joint

# ============================================================================
# TCP 位姿求解器装配模块
#
# 主要功能：
#   1. 加载 MuJoCo 场景和 PINN 模型；
#   2. 组装碰撞检查器、目标关节搜索器、MPPI 控制器和局部 IK；
#   3. 对外提供抓取管线需要的统一接口：读取当前状态、设置目标位姿、规划下一步关节目标。
#
# 主要输入：
#   scene_path       # Path/str，带目标 body 的 MuJoCo XML
#   checkpoint_dir   # Path/str，PINN checkpoint 目录
#   target_transform # np.ndarray(4, 4)，当前阶段目标 TCP 位姿
#   q_current        # np.ndarray(7,)，当前关节角
#
# 主要输出：
#   q_next           # np.ndarray(7,)，下一控制周期关节目标
#   debug            # dict，规划来源、MPPI 代价、碰撞安全、采样参数等调试信息
#   target_q         # np.ndarray(7,)，目标位姿对应的候选关节角
#
# 调用示例：
#   solver = MPPIPoseSolver(scene_path, checkpoint_dir, target_transform)
#   q_next, debug = solver.plan_next_joint_target(q_current)
# ============================================================================


class MPPIPoseSolver:#zzk0527
    def __init__(
        self,
        scene_path,
        checkpoint_dir,
        target_transform=None,
        horizon=18,
        num_samples=512,
        num_iterations=5,
        temperature=1.1,
        delta_q_limit=None,
        noise_sigma=None,
        predictor_mode="pinn",
        pose_solver_tuning: PoseSolverTuning | None = None,
        rollout_cost_tuning: RolloutCostTuning | None = None,
        collision_tuning: CollisionTuning | None = None,
    ):
        self.tuning = PoseSolverTuning() if pose_solver_tuning is None else pose_solver_tuning
        self.rollout_cost_tuning = RolloutCostTuning() if rollout_cost_tuning is None else rollout_cost_tuning
        self.collision_tuning = CollisionTuning() if collision_tuning is None else collision_tuning
        self.scene_path = Path(scene_path).resolve()
        self.model = load_model_from_path(self.scene_path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in LEFT_JOINT_NAMES]
        self.qpos_indices = [self.model.jnt_qposadr[joint_id] for joint_id in self.joint_ids]
        self.dof_indices = [self.model.jnt_dofadr[joint_id] for joint_id in self.joint_ids]
        self.q_mins = np.asarray([self.model.jnt_range[joint_id][0] for joint_id in self.joint_ids], dtype=np.float32)
        self.q_maxs = np.asarray([self.model.jnt_range[joint_id][1] for joint_id in self.joint_ids], dtype=np.float32)
        self.predictor_mode = str(predictor_mode).lower()
        if self.predictor_mode == "pinn":
            from openarm_control.learning.pinn_predictor import Predictor

            self.predictor = Predictor(checkpoint_dir=checkpoint_dir, xml_path=self.scene_path)
        elif self.predictor_mode == "mujoco":
            self.predictor = MuJoCoPredictor(
                model=self.model,
                qpos_indices=self.qpos_indices,
                dof_indices=self.dof_indices,
                q_mins=self.q_mins,
                q_maxs=self.q_maxs,
            )
        else:
            raise ValueError(f"Unsupported predictor_mode: {predictor_mode!r}. Use 'pinn' or 'mujoco'.")

        table_obstacles = extract_scene_box_obstacles(self.model, self.data, tuning=self.collision_tuning)
        right_points, right_radii = collect_static_robot_obstacles(self.model, self.data, tuning=self.collision_tuning)
        object_points, object_radii = collect_scene_object_obstacles(self.model, self.data, tuning=self.collision_tuning)
        self.robot_static_points = right_points.astype(np.float32)
        self.robot_static_radii = right_radii.astype(np.float32)
        self.scene_object_points = object_points.astype(np.float32)
        self.scene_object_radii = object_radii.astype(np.float32)
        if right_points.size == 0:
            static_points = object_points
            static_radii = object_radii
        elif object_points.size == 0:
            static_points = right_points
            static_radii = right_radii
        else:
            static_points = np.concatenate([right_points, object_points], axis=0)
            static_radii = np.concatenate([right_radii, object_radii], axis=0)

        self.table_obstacles = table_obstacles
        self.static_robot_points = static_points.astype(np.float32)
        self.static_robot_radii = static_radii.astype(np.float32)
        self.left_root_pos = self.data.xpos[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, LEFT_ROOT_BODY_NAME)].copy()
        self.left_chain_radii = collect_body_collision_radii(
            self.model,
            [LEFT_ROOT_BODY_NAME] + LEFT_BODY_NAMES,
            tuning=self.collision_tuning,
        )
        self.tcp_attached_offsets_local, self.tcp_attached_radii = collect_tcp_attached_collision_samples(
            self.model,
            self.data,
            LEFT_TCP_BODY_NAME,
            TCP_ATTACHED_COLLISION_GEOM_NAMES,
            tuning=self.collision_tuning,
        )
        self.collision_checker = JointSpaceCollisionChecker(
            predictor=self.predictor,
            table_obstacles=self.table_obstacles,
            static_robot_points=self.static_robot_points,
            static_robot_radii=self.static_robot_radii,
            left_root_pos=self.left_root_pos,
            left_chain_radii=self.left_chain_radii,
            tcp_attached_offsets_local=self.tcp_attached_offsets_local,
            tcp_attached_radii=self.tcp_attached_radii,
            q_mins=self.q_mins,
            q_maxs=self.q_maxs,
            self_extra_clearance=self.collision_tuning.self_extra_clearance_m,
            static_extra_clearance=self.collision_tuning.static_extra_clearance_m,
            self_collision_weight=self.collision_tuning.self_collision_weight,
            static_collision_weight=self.collision_tuning.static_collision_weight,
            validity_tolerance=self.collision_tuning.collision_validity_tolerance,
            numeric_tolerance=self.collision_tuning.guided_path_numeric_tolerance,
            out_of_bounds_penalty=self.collision_tuning.out_of_bounds_penalty,
        )
        # 下降抓取阶段需要允许夹爪靠近目标物体，否则目标物会被当作静态障碍把 TCP 挡在外侧。
        # 该检查器保留桌面、自碰撞和右臂等非目标障碍，不包含待抓物体点。
        self.approach_collision_checker = JointSpaceCollisionChecker(
            predictor=self.predictor,
            table_obstacles=self.table_obstacles,
            static_robot_points=self.robot_static_points,
            static_robot_radii=self.robot_static_radii,
            left_root_pos=self.left_root_pos,
            left_chain_radii=self.left_chain_radii,
            tcp_attached_offsets_local=self.tcp_attached_offsets_local,
            tcp_attached_radii=self.tcp_attached_radii,
            q_mins=self.q_mins,
            q_maxs=self.q_maxs,
            self_extra_clearance=self.collision_tuning.self_extra_clearance_m,
            static_extra_clearance=self.collision_tuning.static_extra_clearance_m,
            self_collision_weight=self.collision_tuning.self_collision_weight,
            static_collision_weight=self.collision_tuning.static_collision_weight,
            validity_tolerance=self.collision_tuning.collision_validity_tolerance,
            numeric_tolerance=self.collision_tuning.guided_path_numeric_tolerance,
            out_of_bounds_penalty=self.collision_tuning.out_of_bounds_penalty,
        )
        self.no_collision_checker = JointSpaceCollisionChecker(
            predictor=self.predictor,
            table_obstacles=[],
            static_robot_points=np.zeros((0, 3), dtype=np.float32),
            static_robot_radii=np.zeros((0,), dtype=np.float32),
            left_root_pos=self.left_root_pos,
            left_chain_radii=self.left_chain_radii,
            tcp_attached_offsets_local=np.zeros((0, 3), dtype=np.float32),
            tcp_attached_radii=np.zeros((0,), dtype=np.float32),
            q_mins=self.q_mins,
            q_maxs=self.q_maxs,
            self_extra_clearance=0.0,
            static_extra_clearance=0.0,
            self_collision_weight=0.0,
            static_collision_weight=0.0,
            validity_tolerance=self.collision_tuning.collision_validity_tolerance,
            numeric_tolerance=self.collision_tuning.guided_path_numeric_tolerance,
            out_of_bounds_penalty=self.collision_tuning.out_of_bounds_penalty,
        )

        if target_transform is None:
            target_transform = get_body_transform(self.model, self.data, "pregrasp_target_pose")
        self.target_transform = np.asarray(target_transform, dtype=np.float32)
        target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)
        q_init = current_left_q(self.model, self.data)
        sampled_target_q = self._solve_target_joint(
            target_transform=target_transform,
            init_q=q_init,
            collision_checker=self.collision_checker,
        )
        target_q = None if sampled_target_q is None else np.asarray(sampled_target_q, dtype=np.float32).copy()
        self.controller = MPPIController(
            predictor=self.predictor,
            q_mins=self.q_mins,
            q_maxs=self.q_maxs,
            horizon=horizon,
            num_samples=num_samples,
            num_iterations=num_iterations,
            temperature=temperature,
            delta_q_limit=delta_q_limit or self.tuning.default_delta_q_limit,
            noise_sigma=noise_sigma or self.tuning.default_noise_sigma,
            target_pos=target_pos,
            target_rot6d=target_rot6d,
            table_obstacles=self.table_obstacles,
            static_robot_points=self.static_robot_points,
            static_robot_radii=self.static_robot_radii,
            left_root_pos=self.left_root_pos,
            left_chain_radii=self.left_chain_radii,
            tcp_attached_offsets_local=self.tcp_attached_offsets_local,
            tcp_attached_radii=self.tcp_attached_radii,
            cost_evaluator=build_pose_alignment_cost_evaluator(self.rollout_cost_tuning),
        )
        self.controller.reset_nominal()
        self.controller.set_target_joint(target_q)
        if target_q is not None:
            self.controller.prime_nominal_towards_joint(q_init, target_q)
        self.initial_q = q_init.copy()
        self.target_q = None if target_q is None else target_q.copy()
        self._near_field_target_refined = False
        self._far_field_plateau_counter = 0
        self._far_field_prev_errors = None
        self._mppi_collision_checker = self.collision_checker

    def shift_robot_base(self, delta_xyz) -> None:
        """Translate the whole robot base in world coordinates at runtime."""
        delta = np.asarray(delta_xyz, dtype=np.float32).reshape(3)
        if not np.all(np.isfinite(delta)) or float(np.linalg.norm(delta)) <= 1e-9:
            return
        base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, ROBOT_BASE_BODY_NAME)
        if base_body_id < 0:
            raise ValueError(f"MuJoCo model is missing body '{ROBOT_BASE_BODY_NAME}'.")
        parent_body_id = int(self.model.body_parentid[base_body_id])
        parent_rot = np.asarray(self.data.xmat[parent_body_id], dtype=np.float64).reshape(3, 3)
        local_delta = parent_rot.T @ delta.astype(np.float64)
        self.model.body_pos[base_body_id] = (
            np.asarray(self.model.body_pos[base_body_id], dtype=np.float64) + local_delta
        )
        mujoco.mj_forward(self.model, self.data)
        root_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, LEFT_ROOT_BODY_NAME)
        if root_body_id < 0:
            raise ValueError(f"MuJoCo model is missing body '{LEFT_ROOT_BODY_NAME}'.")
        self.left_root_pos = self.data.xpos[root_body_id].copy().astype(np.float32)

        if hasattr(self.predictor, "world_translation"):
            self.predictor.world_translation = (
                np.asarray(self.predictor.world_translation, dtype=np.float32) + delta
            ).astype(np.float32)
        if hasattr(self.predictor, "sync_base_state_from_model"):
            self.predictor.sync_base_state_from_model()

        for checker in (self.collision_checker, self.approach_collision_checker, self.no_collision_checker):
            checker.left_root_pos = self.left_root_pos.copy()
        self.controller.left_root_pos = self.left_root_pos.copy()
        self.clear_target_joint(reset_nominal=True)

    def shift_left_robot_base(self, delta_xyz) -> None:
        """Backward-compatible alias; base shifts now move the whole robot."""
        self.shift_robot_base(delta_xyz)

    def get_current_q(self):
        return current_left_q(self.model, self.data)

    def set_joint_angles(self, q):
        set_left_arm_configuration(self.model, self.data, np.asarray(q, dtype=np.float32), self.qpos_indices)

    def get_current_tcp_transform(self):
        return get_body_transform(self.model, self.data, LEFT_TCP_BODY_NAME)

    def get_current_tcp_jacobian_singularity_metrics(self) -> dict[str, float]:
        tcp_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, LEFT_TCP_BODY_NAME)
        if tcp_body_id < 0:
            return {
                "tcp_min_singular_value": float("nan"),
                "tcp_condition_number": float("nan"),
            }
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacBody(self.model, self.data, jacp, jacr, tcp_body_id)
        task_jacobian = np.concatenate(
            [jacp[:, self.dof_indices], jacr[:, self.dof_indices]],
            axis=0,
        )
        singular_values = np.linalg.svd(task_jacobian, compute_uv=False)
        if singular_values.size == 0:
            min_sv = max_sv = float("nan")
        else:
            min_sv = float(np.min(singular_values))
            max_sv = float(np.max(singular_values))
        condition_number = float("inf") if min_sv <= 1e-9 else float(max_sv / min_sv)
        return {
            "tcp_min_singular_value": min_sv,
            "tcp_condition_number": condition_number,
        }

    def get_current_joint_limit_metrics(self) -> dict[str, float]:
        q = np.asarray(self.get_current_q(), dtype=np.float32)
        q_ranges = np.maximum(self.q_maxs - self.q_mins, 1e-6)
        lower_margin = (q - self.q_mins) / q_ranges
        upper_margin = (self.q_maxs - q) / q_ranges
        nearest_margin = np.minimum(lower_margin, upper_margin)
        return {
            "joint_limit_min_margin_ratio": float(np.min(nearest_margin)),
            "joint_limit_nearest_joint_index": float(np.argmin(nearest_margin)),
        }

    def _solve_target_joint(self, target_transform, init_q, collision_checker=None):
        """Generate a target joint anchor for MPPI without changing the public solver API."""
        init_q = np.asarray(init_q, dtype=np.float32)
        if self.predictor_mode == "mujoco":
            return None
        return solve_target_joint_multistart(
            predictor=self.predictor,
            target_transform=target_transform,
            q_mins=self.q_mins,
            q_maxs=self.q_maxs,
            init_q=init_q,
            collision_checker=collision_checker,
        )

    def set_target_transform(self, target_transform, update_target_joint: bool = True):
        self.target_transform = np.asarray(target_transform, dtype=np.float32)
        self.controller.set_target_transform(self.target_transform)
        if not bool(update_target_joint):
            self.target_q = None
            self.controller.set_target_joint(None)
            self._near_field_target_refined = False
            self._reset_far_field_plateau_state()
            return
        target_collision_checker = getattr(self, "_mppi_collision_checker", self.collision_checker)
        sampled_target_q = self._solve_target_joint(
            target_transform=self.target_transform,
            init_q=self.get_current_q(),
            collision_checker=target_collision_checker,
        )
        target_q = None if sampled_target_q is None else np.asarray(sampled_target_q, dtype=np.float32).copy()
        self.controller.set_target_joint(target_q)
        if target_q is not None:
            self.controller.prime_nominal_towards_joint(self.get_current_q(), target_q)
        self.target_q = None if target_q is None else target_q.copy()
        self._near_field_target_refined = False
        self._reset_far_field_plateau_state()

    def set_cost_evaluator(self, cost_evaluator):
        self.controller.set_cost_evaluator(cost_evaluator)

    def use_full_collision_environment(self):
        """让后续 MPPI rollout 检查桌面、机器人和场景物体。"""
        self.controller.set_collision_environment(
            table_obstacles=self.table_obstacles,
            static_robot_points=self.static_robot_points,
            static_robot_radii=self.static_robot_radii,
            tcp_attached_offsets_local=self.tcp_attached_offsets_local,
            tcp_attached_radii=self.tcp_attached_radii,
        )
        self._mppi_collision_checker = self.collision_checker

    def use_approach_collision_environment(self):
        """让后续 MPPI rollout 只避开桌面和机器人，不把待抓物体当作障碍物。"""
        self.controller.set_collision_environment(
            table_obstacles=self.table_obstacles,
            static_robot_points=self.robot_static_points,
            static_robot_radii=self.robot_static_radii,
            tcp_attached_offsets_local=self.tcp_attached_offsets_local,
            tcp_attached_radii=self.tcp_attached_radii,
        )
        self._mppi_collision_checker = self.approach_collision_checker

    def use_no_collision_environment(self):
        """Disable rollout collision costs while preserving joint-limit clipping/checks."""
        self.controller.set_collision_environment(
            table_obstacles=[],
            static_robot_points=np.zeros((0, 3), dtype=np.float32),
            static_robot_radii=np.zeros((0,), dtype=np.float32),
            tcp_attached_offsets_local=np.zeros((0, 3), dtype=np.float32),
            tcp_attached_radii=np.zeros((0,), dtype=np.float32),
        )
        self._mppi_collision_checker = self.no_collision_checker

    def get_no_collision_checker(self):
        return self.no_collision_checker

    def set_sampling_params(
        self,
        delta_q_limit=None,
        noise_sigma=None,
        temperature=None,
        num_samples=None,
        num_iterations=None,
    ):
        self.controller.set_sampling_params(
            delta_q_limit=delta_q_limit,
            noise_sigma=noise_sigma,
            temperature=temperature,
            num_samples=num_samples,
            num_iterations=num_iterations,
        )

    def clear_target_joint(self, reset_nominal=True):
        self.target_q = None
        self.controller.set_target_joint(None)
        self._reset_far_field_plateau_state()
        if reset_nominal:
            self.controller.reset_nominal()

    def refine_target_joint_from_current(
        self,
        q_init=None,
        num_steps=None,
        position_weights=None,
        orientation_weight=None,
        damping=None,
        max_delta_q=None,
        nullspace_gain=0.0,
    ):
        num_steps = self.tuning.target_refine_num_steps if num_steps is None else int(num_steps)
        position_weights = self.tuning.target_refine_position_weights if position_weights is None else position_weights
        orientation_weight = self.tuning.target_refine_orientation_weight if orientation_weight is None else orientation_weight
        damping = self.tuning.target_refine_damping if damping is None else damping
        max_delta_q = self.tuning.target_refine_max_delta_q if max_delta_q is None else max_delta_q
        q_init = self.get_current_q() if q_init is None else np.asarray(q_init, dtype=np.float32)
        refined_target_q = solve_local_pose_goal_joint(
            predictor=self.predictor,
            target_transform=self.target_transform,
            q_init=q_init,
            q_mins=self.q_mins,
            q_maxs=self.q_maxs,
            collision_checker=self.collision_checker,
            nominal_q=q_init,
            position_weights=position_weights,
            orientation_weight=orientation_weight,
            num_steps=num_steps,
            damping=damping,
            max_delta_q=max_delta_q,
            nullspace_gain=nullspace_gain,
        )
        self.target_q = refined_target_q.copy()
        self.controller.set_target_joint(self.target_q)
        self.controller.reset_nominal()
        self.controller.prime_nominal_towards_joint(q_init, self.target_q)
        self._near_field_target_refined = True
        self._reset_far_field_plateau_state()
        return refined_target_q.copy()

    def _reset_far_field_plateau_state(self):
        self._far_field_plateau_counter = 0
        self._far_field_prev_errors = None

    def _far_field_guidance_plateaued(self, current_metrics):
        """检测远场关节引导是否已经没有有效收敛进展。"""
        current_errors = {
            "pos_err": float(current_metrics["pos_err"]),
            "ori_err_deg": float(np.degrees(current_metrics["ori_err"])),
            "joint_err": float(current_metrics.get("joint_err", 0.0)),
        }
        previous_errors = self._far_field_prev_errors
        self._far_field_prev_errors = current_errors
        if previous_errors is None:
            self._far_field_plateau_counter = 0
            return False

        pos_progress = previous_errors["pos_err"] - current_errors["pos_err"]
        ori_progress = previous_errors["ori_err_deg"] - current_errors["ori_err_deg"]
        joint_progress = previous_errors["joint_err"] - current_errors["joint_err"]
        stalled = (
            pos_progress <= float(self.tuning.plateau_pos_progress_threshold_m)
            and ori_progress <= float(self.tuning.plateau_ori_progress_threshold_deg)
            and joint_progress <= float(self.tuning.plateau_joint_progress_threshold_rad)
        )
        if stalled:
            self._far_field_plateau_counter += 1
        else:
            self._far_field_plateau_counter = 0
        return self._far_field_plateau_counter >= int(self.tuning.plateau_required_count)

    def solve_local_pose_target_q(
        self,
        q_init=None,
        num_steps=None,
        position_weights=None,
        position_error_frame="world",
        orientation_weight=None,
        damping=None,
        max_delta_q=None,
        nullspace_gain=0.0,
        collision_checker=None,
        collision_weight=None,
    ):
        num_steps = self.tuning.local_pose_num_steps if num_steps is None else int(num_steps)
        position_weights = self.tuning.local_pose_position_weights if position_weights is None else position_weights
        orientation_weight = self.tuning.local_pose_orientation_weight if orientation_weight is None else orientation_weight
        damping = self.tuning.local_pose_damping if damping is None else damping
        max_delta_q = self.tuning.local_pose_max_delta_q if max_delta_q is None else max_delta_q
        collision_weight = self.tuning.local_pose_collision_weight if collision_weight is None else collision_weight
        q_init = self.get_current_q() if q_init is None else np.asarray(q_init, dtype=np.float32)
        return solve_local_pose_goal_joint(
            predictor=self.predictor,
            target_transform=self.target_transform,
            q_init=q_init,
            q_mins=self.q_mins,
            q_maxs=self.q_maxs,
            collision_checker=self.collision_checker if collision_checker is None else collision_checker,
            nominal_q=q_init,
            position_weights=position_weights,
            position_error_frame=position_error_frame,
            orientation_weight=orientation_weight,
            num_steps=num_steps,
            damping=damping,
            max_delta_q=max_delta_q,
            nullspace_gain=nullspace_gain,
            collision_weight=collision_weight,
        ).astype(np.float32)

    def solve_model_pose_target_q(
        self,
        q_init=None,
        nominal_q=None,
        position_weights=None,
        position_error_frame="world",
        orientation_weight=None,
        num_steps=None,
        damping=None,
        max_delta_q=None,
        nullspace_gain=0.0,
        pos_tolerance=None,
        ori_tolerance_deg=None,
    ):
        position_weights = self.tuning.model_pose_position_weights if position_weights is None else position_weights
        orientation_weight = self.tuning.model_pose_orientation_weight if orientation_weight is None else orientation_weight
        num_steps = self.tuning.model_pose_num_steps if num_steps is None else int(num_steps)
        damping = self.tuning.model_pose_damping if damping is None else damping
        max_delta_q = self.tuning.model_pose_max_delta_q if max_delta_q is None else max_delta_q
        pos_tolerance = self.tuning.model_pose_pos_tolerance_m if pos_tolerance is None else pos_tolerance
        ori_tolerance_deg = self.tuning.model_pose_ori_tolerance_deg if ori_tolerance_deg is None else ori_tolerance_deg
        q_init = self.get_current_q() if q_init is None else np.asarray(q_init, dtype=np.float32)
        nominal_q = q_init if nominal_q is None else np.asarray(nominal_q, dtype=np.float32)
        return solve_model_pose_goal_joint(
            model=self.model,
            data=self.data,
            tcp_body_name=LEFT_TCP_BODY_NAME,
            q_init=q_init,
            qpos_indices=self.qpos_indices,
            dof_indices=self.dof_indices,
            q_mins=self.q_mins,
            q_maxs=self.q_maxs,
            target_transform=self.target_transform,
            nominal_q=nominal_q,
            position_weights=position_weights,
            position_error_frame=position_error_frame,
            orientation_weight=orientation_weight,
            num_steps=num_steps,
            damping=damping,
            max_delta_q=max_delta_q,
            nullspace_gain=nullspace_gain,
            pos_tolerance=pos_tolerance,
            ori_tolerance_deg=ori_tolerance_deg,
        ).astype(np.float32)

    def joint_motion_collision_metrics(
        self,
        q_start,
        q_end,
        penalty_limit=None,
        edge_step=None,
        collision_checker=None,
    ):
        edge_step = self.collision_tuning.guided_path_edge_step_rad if edge_step is None else edge_step
        checker = self._mppi_collision_checker if collision_checker is None else collision_checker
        q_start = np.clip(np.asarray(q_start, dtype=np.float32).reshape(7), self.q_mins, self.q_maxs)
        q_end = np.clip(np.asarray(q_end, dtype=np.float32).reshape(7), self.q_mins, self.q_maxs)
        start_penalty = float(checker.collision_penalty(q_start)[0])
        end_penalty = float(checker.collision_penalty(q_end)[0])
        if penalty_limit is None:
            validity_tolerance = float(checker.validity_tolerance)
            if start_penalty <= validity_tolerance:
                penalty_limit = validity_tolerance
            else:
                penalty_limit = start_penalty + float(self.collision_tuning.guided_path_allowed_penalty_rise)
        metrics = checker.segment_collision_metrics(
            q_start,
            q_end,
            edge_step=edge_step,
            penalty_limit=penalty_limit,
            clip_to_bounds=False,
        )
        metrics["start_penalty"] = start_penalty
        metrics["end_penalty"] = end_penalty
        if (
            not bool(metrics.get("is_path_safe", False))
            and not bool(metrics.get("has_hard_collision", True))
            and float(metrics["max_penalty"]) <= float(self.collision_tuning.soft_collision_validity_tolerance)
        ):
            metrics["is_path_safe"] = True
            metrics["soft_margin_relaxed"] = True
        else:
            metrics["soft_margin_relaxed"] = False
        if start_penalty > float(checker.validity_tolerance):
            if bool(metrics.get("has_hard_collision", True)):
                metrics["is_path_safe"] = bool(
                    metrics["is_path_safe"]
                    and end_penalty <= start_penalty + 1e-6
                )
            elif float(metrics["max_penalty"]) <= float(self.collision_tuning.soft_collision_validity_tolerance):
                metrics["is_path_safe"] = True
                metrics["soft_margin_relaxed"] = True
        return metrics

    def is_joint_motion_safe(self, q_start, q_end, penalty_limit=None, edge_step=None):
        edge_step = self.collision_tuning.guided_path_edge_step_rad if edge_step is None else edge_step
        return bool(
            self.joint_motion_collision_metrics(
                q_start,
                q_end,
                penalty_limit=penalty_limit,
                edge_step=edge_step,
            )["is_path_safe"]
        )

    def get_approach_collision_checker(self):
        """返回下降抓取使用的碰撞检查器：忽略待抓目标物，保留环境和机器人约束。"""
        return self.approach_collision_checker

    def _path_augmented_score(self, endpoint_score, path_metrics):
        path_excess = max(0.0, float(path_metrics["max_penalty"]) - float(path_metrics["penalty_limit"]))
        return float(endpoint_score) + float(self.collision_tuning.guided_path_mean_weight) * float(path_metrics["mean_penalty"]) + (
            float(self.collision_tuning.guided_path_excess_weight) * path_excess * path_excess
        )

    def _select_guided_candidate(self, q_current, guided_delta, collision_checker=None):
        checker = self._mppi_collision_checker if collision_checker is None else collision_checker
        best_safe = None
        best_any = None
        for scale in self.collision_tuning.guided_path_step_scales:
            q_candidate = np.clip(q_current + float(scale) * guided_delta, self.q_mins, self.q_maxs)
            endpoint_score = score_joint_target_candidate(
                predictor=self.predictor,
                q_candidate=q_candidate,
                target_pos=self.controller.target_pos,
                target_rot6d=self.controller.target_rot6d,
                target_q=self.target_q,
                collision_checker=checker,
            )
            path_metrics = self.joint_motion_collision_metrics(
                q_current,
                q_candidate,
                collision_checker=checker,
            )
            path_score = self._path_augmented_score(endpoint_score["score"], path_metrics)
            candidate = {
                "q": q_candidate,
                "endpoint_score": endpoint_score,
                "path_metrics": path_metrics,
                "path_score": path_score,
                "scale": float(scale),
            }
            if best_any is None or path_score < best_any["path_score"]:
                best_any = candidate
            if path_metrics["is_path_safe"] and (best_safe is None or path_score < best_safe["path_score"]):
                best_safe = candidate
        return best_safe if best_safe is not None else best_any

    def _guided_debug(
        self,
        guided_score,
        path_metrics,
        path_score,
        selected_source,
        delta_q_limit,
        noise_sigma,
        temperature,
        num_samples,
        num_iterations,
        mppi_skipped,
        guided_scale=1.0,
    ):
        return {
            "best_cost": float(path_score),
            "mean_cost": float(path_score),
            "terminal_pos_error": float(guided_score["pos_err"]),
            "terminal_ori_error": float(guided_score["ori_err"]),
            "cost_profile": self.controller.cost_evaluator.profile.name,
            "tracking_cost": float(guided_score["score"]),
            "action_smooth_cost": 0.0,
            "collision_safety_cost": float(path_metrics["max_penalty"]),
            "total_cost": float(path_score),
            "cost_history": [],
            "selected_source": selected_source,
            "selected_candidate_score": float(path_score),
            "guided_terminal_pos_error": float(guided_score["pos_err"]),
            "guided_terminal_ori_error": float(guided_score["ori_err"]),
            "guided_scale": float(guided_scale),
            "path_collision_max": float(path_metrics["max_penalty"]),
            "path_collision_mean": float(path_metrics["mean_penalty"]),
            "path_collision_limit": float(path_metrics["penalty_limit"]),
            "path_collision_safe": bool(path_metrics["is_path_safe"]),
            "mppi_delta_scale": float(delta_q_limit[0] / self.controller.delta_q_limit[0]),
            "mppi_noise_scale": float(noise_sigma[0] / self.controller.noise_sigma[0]),
            "mppi_temperature": float(temperature),
            "mppi_num_samples": int(num_samples),
            "mppi_num_iterations": int(num_iterations),
            "mppi_skipped": bool(mppi_skipped),
        }

    def evaluate_target_pose_error(self, q_candidate=None, target_transform=None):
        original_qpos = self.data.qpos.copy()
        original_qvel = self.data.qvel.copy()
        original_time = float(self.data.time)
        try:
            if q_candidate is not None:
                self.data.qvel[:] = 0.0
                for qpos_index, q_value in zip(self.qpos_indices, np.asarray(q_candidate, dtype=np.float32)):
                    self.data.qpos[qpos_index] = q_value
                mujoco.mj_forward(self.model, self.data)
            tcp_transform = self.get_current_tcp_transform()
            target = self.target_transform if target_transform is None else np.asarray(target_transform, dtype=np.float32)
            tcp_pos, tcp_rot6d = transform_to_pos_rot6d(tcp_transform)
            target_pos, target_rot6d = transform_to_pos_rot6d(target)
            return {
                "pos_err": float(np.linalg.norm(tcp_pos - target_pos)),
                "ori_err_deg": float(np.degrees(orientation_error(tcp_rot6d[None, :], target_rot6d)[0])),
            }
        finally:
            self.data.qpos[:] = original_qpos
            self.data.qvel[:] = original_qvel
            self.data.time = original_time
            mujoco.mj_forward(self.model, self.data)

    def plan_next_joint_target(
        self,
        q_current=None,
        delta_q_limit=None,
        noise_sigma=None,
        temperature=None,
        num_samples=None,
        num_iterations=None,
    ):
        if q_current is None:
            q_current = self.get_current_q()
        q_current = np.asarray(q_current, dtype=np.float32)
        current_metrics = None
        base_delta_q_limit = self.controller.delta_q_limit if delta_q_limit is None else np.asarray(delta_q_limit, dtype=np.float32)
        base_noise_sigma = self.controller.noise_sigma if noise_sigma is None else np.asarray(noise_sigma, dtype=np.float32)
        base_temperature = self.controller.temperature if temperature is None else float(temperature)
        base_num_samples = self.controller.num_samples if num_samples is None else int(num_samples)
        base_num_iterations = self.controller.num_iterations if num_iterations is None else int(num_iterations)
        delta_q_limit = base_delta_q_limit
        noise_sigma = base_noise_sigma
        temperature = base_temperature
        num_samples = base_num_samples
        num_iterations = base_num_iterations
        active_collision_checker = self._mppi_collision_checker
        if self.target_q is not None:
            current_metrics = score_joint_target_candidate(
                predictor=self.predictor,
                q_candidate=q_current,
                target_pos=self.controller.target_pos,
                target_rot6d=self.controller.target_rot6d,
                target_q=self.target_q,
                collision_checker=active_collision_checker,
            )
            pos_err = float(current_metrics["pos_err"])
            ori_err_deg = float(np.degrees(current_metrics["ori_err"]))
            if (
                pos_err < float(self.tuning.near_pos_threshold_m)
                and ori_err_deg < float(self.tuning.near_ori_threshold_deg)
            ):
                delta_q_limit = float(self.tuning.near_delta_q_scale) * base_delta_q_limit
                noise_sigma = float(self.tuning.near_noise_sigma_scale) * base_noise_sigma
                temperature = float(self.tuning.near_temperature_scale) * base_temperature
                num_samples = min(base_num_samples, int(self.tuning.near_max_samples))
                num_iterations = min(base_num_iterations, int(self.tuning.near_max_iterations))
            elif (
                pos_err < float(self.tuning.mid_pos_threshold_m)
                and ori_err_deg < float(self.tuning.mid_ori_threshold_deg)
            ):
                delta_q_limit = float(self.tuning.mid_delta_q_scale) * base_delta_q_limit
                noise_sigma = float(self.tuning.mid_noise_sigma_scale) * base_noise_sigma
                temperature = float(self.tuning.mid_temperature_scale) * base_temperature
                num_samples = min(base_num_samples, int(self.tuning.mid_max_samples))
                num_iterations = min(base_num_iterations, int(self.tuning.mid_max_iterations))

        if self.target_q is None:
            q_mppi, debug = self.controller.command(
                q_current,
                delta_q_limit=delta_q_limit,
                noise_sigma=noise_sigma,
                temperature=temperature,
                num_samples=num_samples,
                num_iterations=num_iterations,
            )
            mppi_path_metrics = self.joint_motion_collision_metrics(
                q_current,
                q_mppi,
                collision_checker=active_collision_checker,
            )
            debug["selected_source"] = "mppi"
            debug["path_collision_max"] = float(mppi_path_metrics["max_penalty"])
            debug["path_collision_mean"] = float(mppi_path_metrics["mean_penalty"])
            debug["path_collision_limit"] = float(mppi_path_metrics["penalty_limit"])
            debug["path_collision_safe"] = bool(mppi_path_metrics["is_path_safe"])
            debug["path_min_hard_margin_m"] = float(mppi_path_metrics.get("min_hard_margin_m", float("nan")))
            debug["path_min_soft_margin_m"] = float(mppi_path_metrics.get("min_soft_margin_m", float("nan")))
            debug["path_has_hard_collision"] = bool(mppi_path_metrics.get("has_hard_collision", True))
            debug["mppi_delta_scale"] = float(delta_q_limit[0] / self.controller.delta_q_limit[0])
            debug["mppi_noise_scale"] = float(noise_sigma[0] / self.controller.noise_sigma[0])
            debug["mppi_temperature"] = float(temperature)
            debug["mppi_num_samples"] = int(num_samples)
            debug["mppi_num_iterations"] = int(num_iterations)
            debug["mppi_skipped"] = False
            mppi_reduces_collision = bool(
                not bool(mppi_path_metrics.get("has_hard_collision", True))
                or (
                    float(mppi_path_metrics.get("start_penalty", 0.0)) > float(active_collision_checker.validity_tolerance)
                    and float(mppi_path_metrics["end_penalty"])
                    <= float(mppi_path_metrics["start_penalty"]) + float(self.collision_tuning.collision_recovery_allowed_penalty_rise)
                )
            )
            if (
                bool(mppi_path_metrics.get("has_hard_collision", True))
                and not bool(mppi_path_metrics["is_path_safe"])
                and not mppi_reduces_collision
            ):
                hold_metrics = self.joint_motion_collision_metrics(
                    q_current,
                    q_current,
                    collision_checker=active_collision_checker,
                )
                debug["selected_source"] = "hold_collision_guard"
                debug["best_cost"] = float("inf")
                debug["path_collision_max"] = float(hold_metrics["max_penalty"])
                debug["path_collision_mean"] = float(hold_metrics["mean_penalty"])
                debug["path_collision_limit"] = float(hold_metrics["penalty_limit"])
                debug["path_collision_safe"] = bool(hold_metrics["is_path_safe"])
                debug["path_min_hard_margin_m"] = float(hold_metrics.get("min_hard_margin_m", float("nan")))
                debug["path_min_soft_margin_m"] = float(hold_metrics.get("min_soft_margin_m", float("nan")))
                debug["path_has_hard_collision"] = bool(hold_metrics.get("has_hard_collision", True))
                debug["collision_safety_cost"] = float(hold_metrics["max_penalty"])
                debug["total_cost"] = float("inf")
                return q_current.copy(), debug
            if mppi_reduces_collision and not bool(mppi_path_metrics["is_path_safe"]):
                debug["selected_source"] = "mppi_collision_recovery"
            return q_mppi, debug

        guided_delta = np.clip(self.target_q - q_current, -self.controller.delta_q_limit, self.controller.delta_q_limit)
        if current_metrics is None:
            current_metrics = score_joint_target_candidate(
                predictor=self.predictor,
                q_candidate=q_current,
                target_pos=self.controller.target_pos,
                target_rot6d=self.controller.target_rot6d,
                target_q=self.target_q,
                collision_checker=active_collision_checker,
            )

        guided_candidate = self._select_guided_candidate(
            q_current,
            guided_delta,
            collision_checker=active_collision_checker,
        )
        q_guided = guided_candidate["q"]
        guided_score = guided_candidate["endpoint_score"]
        guided_path_metrics = guided_candidate["path_metrics"]
        guided_path_score = guided_candidate["path_score"]
        guided_path_safe = bool(guided_path_metrics["is_path_safe"])

        force_guided = (
            current_metrics["joint_err"] > float(self.tuning.far_field_joint_err_threshold_rad)
            or current_metrics["pos_err"] > float(self.tuning.far_field_pos_threshold_m)
            or float(np.degrees(current_metrics["ori_err"])) > float(self.tuning.far_field_ori_threshold_deg)
        )
        far_field_plateaued = self._far_field_guidance_plateaued(current_metrics) if force_guided else False
        # guided target 只用于初始化 MPPI nominal，不再作为实际执行输出。
        # 这样每个位姿跟踪阶段的 q_next 都来自 PINN rollout + MPPI 代价优化。
        if not force_guided:
            self._reset_far_field_plateau_state()

        if self.target_q is not None:
            nominal_target_q = self.target_q if guided_path_safe else q_guided
            self.controller.prime_nominal_towards_joint(q_current, nominal_target_q)
        q_mppi, debug = self.controller.command(
            q_current,
            delta_q_limit=delta_q_limit,
            noise_sigma=noise_sigma,
            temperature=temperature,
            num_samples=num_samples,
            num_iterations=num_iterations,
        )

        mppi_score = score_joint_target_candidate(
            predictor=self.predictor,
            q_candidate=q_mppi,
            target_pos=self.controller.target_pos,
            target_rot6d=self.controller.target_rot6d,
            target_q=self.target_q,
            collision_checker=active_collision_checker,
        )
        mppi_path_metrics = self.joint_motion_collision_metrics(
            q_current,
            q_mppi,
            collision_checker=active_collision_checker,
        )
        mppi_path_score = self._path_augmented_score(mppi_score["score"], mppi_path_metrics)
        mppi_path_safe = bool(mppi_path_metrics["is_path_safe"])
        mppi_reduces_collision = bool(
            not bool(mppi_path_metrics.get("has_hard_collision", True))
            or (
                float(mppi_path_metrics.get("start_penalty", 0.0)) > float(active_collision_checker.validity_tolerance)
                and float(mppi_path_metrics["end_penalty"])
                <= float(mppi_path_metrics["start_penalty"]) + float(self.collision_tuning.collision_recovery_allowed_penalty_rise)
            )
        )
        guided_has_hard_collision = bool(guided_path_metrics.get("has_hard_collision", True))
        mppi_has_hard_collision = bool(mppi_path_metrics.get("has_hard_collision", True))
        guided_reduces_hard_collision = bool(
            guided_has_hard_collision
            and float(guided_path_metrics.get("start_penalty", 0.0)) > float(active_collision_checker.validity_tolerance)
            and float(guided_path_metrics["end_penalty"])
            <= float(guided_path_metrics["start_penalty"]) + float(self.collision_tuning.collision_recovery_allowed_penalty_rise)
        )
        mppi_reduces_hard_collision = bool(
            mppi_has_hard_collision
            and float(mppi_path_metrics.get("start_penalty", 0.0)) > float(active_collision_checker.validity_tolerance)
            and float(mppi_path_metrics["end_penalty"])
            <= float(mppi_path_metrics["start_penalty"]) + float(self.collision_tuning.collision_recovery_allowed_penalty_rise)
        )
        if (
            guided_has_hard_collision
            and mppi_has_hard_collision
            and not guided_path_safe
            and not mppi_path_safe
            and not mppi_reduces_collision
            and not guided_reduces_hard_collision
            and not mppi_reduces_hard_collision
        ):
            hold_metrics = self.joint_motion_collision_metrics(
                q_current,
                q_current,
                collision_checker=active_collision_checker,
            )
            debug["best_cost"] = float("inf")
            debug["selected_source"] = "hold_collision_guard"
            debug["selected_candidate_score"] = float("inf")
            debug["guided_terminal_pos_error"] = float(guided_score["pos_err"])
            debug["guided_terminal_ori_error"] = float(guided_score["ori_err"])
            debug["guided_path_collision_max"] = float(guided_path_metrics["max_penalty"])
            debug["guided_path_collision_limit"] = float(guided_path_metrics["penalty_limit"])
            debug["mppi_path_collision_max"] = float(mppi_path_metrics["max_penalty"])
            debug["mppi_path_collision_limit"] = float(mppi_path_metrics["penalty_limit"])
            debug["path_collision_max"] = float(hold_metrics["max_penalty"])
            debug["path_collision_mean"] = float(hold_metrics["mean_penalty"])
            debug["path_collision_limit"] = float(hold_metrics["penalty_limit"])
            debug["path_collision_safe"] = bool(hold_metrics["is_path_safe"])
            debug["path_min_hard_margin_m"] = float(hold_metrics.get("min_hard_margin_m", float("nan")))
            debug["path_min_soft_margin_m"] = float(hold_metrics.get("min_soft_margin_m", float("nan")))
            debug["path_has_hard_collision"] = bool(hold_metrics.get("has_hard_collision", True))
            debug["collision_safety_cost"] = float(hold_metrics["max_penalty"])
            debug["total_cost"] = float("inf")
            debug["mppi_delta_scale"] = float(delta_q_limit[0] / self.controller.delta_q_limit[0])
            debug["mppi_noise_scale"] = float(noise_sigma[0] / self.controller.noise_sigma[0])
            debug["mppi_temperature"] = float(temperature)
            debug["mppi_num_samples"] = int(num_samples)
            debug["mppi_num_iterations"] = int(num_iterations)
            debug["mppi_skipped"] = False
            debug["far_field_plateau_counter"] = int(self._far_field_plateau_counter)
            debug["far_field_plateaued"] = bool(far_field_plateaued)
            return q_current.copy(), debug

        debug["best_cost"] = float(mppi_path_score)
        if mppi_reduces_collision and not mppi_path_safe:
            debug["selected_source"] = "mppi_collision_recovery"
        else:
            debug["selected_source"] = "mppi_after_far_field_plateau" if far_field_plateaued else "mppi"
        debug["selected_candidate_score"] = float(mppi_path_score)
        debug["guided_terminal_pos_error"] = float(guided_score["pos_err"])
        debug["guided_terminal_ori_error"] = float(guided_score["ori_err"])
        debug["guided_path_collision_max"] = float(guided_path_metrics["max_penalty"])
        debug["guided_path_collision_limit"] = float(guided_path_metrics["penalty_limit"])
        debug["path_collision_max"] = float(mppi_path_metrics["max_penalty"])
        debug["path_collision_mean"] = float(mppi_path_metrics["mean_penalty"])
        debug["path_collision_limit"] = float(mppi_path_metrics["penalty_limit"])
        debug["path_collision_safe"] = bool(mppi_path_metrics["is_path_safe"])
        debug["path_min_hard_margin_m"] = float(mppi_path_metrics.get("min_hard_margin_m", float("nan")))
        debug["path_min_soft_margin_m"] = float(mppi_path_metrics.get("min_soft_margin_m", float("nan")))
        debug["path_has_hard_collision"] = bool(mppi_path_metrics.get("has_hard_collision", True))
        debug["collision_safety_cost"] = float(mppi_path_metrics["max_penalty"])
        debug["total_cost"] = float(mppi_path_score)
        debug["mppi_delta_scale"] = float(delta_q_limit[0] / self.controller.delta_q_limit[0])
        debug["mppi_noise_scale"] = float(noise_sigma[0] / self.controller.noise_sigma[0])
        debug["mppi_temperature"] = float(temperature)
        debug["mppi_num_samples"] = int(num_samples)
        debug["mppi_num_iterations"] = int(num_iterations)
        debug["mppi_skipped"] = False
        debug["far_field_plateau_counter"] = int(self._far_field_plateau_counter)
        debug["far_field_plateaued"] = bool(far_field_plateaued)
        return q_mppi, debug

    def close(self):
        self.predictor.close()

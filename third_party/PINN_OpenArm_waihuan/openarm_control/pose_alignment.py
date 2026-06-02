"""pose-align 阶段的锚点求解与确定性精修工具。

输入:
- 当前关节状态、目标 TCP 位姿、关节上下限、碰撞检查器。
- 配置中心 `config.py` 中定义的采样搜索参数与 LM 精修参数。

输出:
- 适合作为 pose-align 参考锚点的关节解。
- 采样阶段与确定性精修阶段的调试信息。
"""

from __future__ import annotations

import numpy as np

from .config import POSE_ANCHOR_REFINEMENT_CONFIGS
from .config import POSE_ANCHOR_SEARCH_CONFIGS
from .controllers.mppi_pose_controller import rot6d_to_matrix
from .controllers.mppi_pose_controller import transform_to_pos_rot6d
from .planning.global_joint_planner import solve_pose_goal_joint


def solve_pose_anchor_candidate(
    predictor,
    target_transform,
    q_mins,
    q_maxs,
    init_q,
    collision_checker,
    stage_name: str,
):
    """仅执行一次采样式锚点搜索。"""

    if stage_name not in POSE_ANCHOR_SEARCH_CONFIGS:
        raise ValueError(f"Unknown pose anchor stage: {stage_name}")

    return solve_pose_goal_joint(
        predictor=predictor,
        target_transform=target_transform,
        q_mins=q_mins,
        q_maxs=q_maxs,
        init_q=init_q,
        collision_checker=collision_checker,
        **POSE_ANCHOR_SEARCH_CONFIGS[stage_name],
    )


def _orientation_error_vector(current_rot6d, target_rot6d):
    """把姿态误差写成 3 维小角度向量，便于做 DLS/LM 修正。"""

    current_rot = rot6d_to_matrix(np.asarray(current_rot6d, dtype=np.float32))[0]
    target_rot = rot6d_to_matrix(np.asarray(target_rot6d, dtype=np.float32))[0]
    relative_rot = target_rot @ current_rot.T
    return 0.5 * np.array(
        [
            relative_rot[2, 1] - relative_rot[1, 2],
            relative_rot[0, 2] - relative_rot[2, 0],
            relative_rot[1, 0] - relative_rot[0, 1],
        ],
        dtype=np.float32,
    )


def _compute_orientation_jacobian(
    predictor,
    q_now,
    target_rot6d,
    q_mins,
    q_maxs,
    finite_difference_eps,
):
    """用中心差分近似姿态误差对关节的 Jacobian。"""

    q_now = np.asarray(q_now, dtype=np.float32).reshape(7)
    samples = []
    deltas = []
    for joint_idx in range(7):
        q_plus = q_now.copy()
        q_minus = q_now.copy()
        q_plus[joint_idx] = np.clip(
            q_plus[joint_idx] + float(finite_difference_eps),
            q_mins[joint_idx],
            q_maxs[joint_idx],
        )
        q_minus[joint_idx] = np.clip(
            q_minus[joint_idx] - float(finite_difference_eps),
            q_mins[joint_idx],
            q_maxs[joint_idx],
        )
        samples.extend([q_plus, q_minus])
        deltas.append(max(float(q_plus[joint_idx] - q_minus[joint_idx]), 1e-6))

    pose_batch = predictor.predict(np.asarray(samples, dtype=np.float32))
    _, rot6d_batch = predictor.extract_tcp_pose(pose_batch)

    jacobian = np.zeros((3, 7), dtype=np.float32)
    for joint_idx in range(7):
        rot_plus = rot6d_batch[2 * joint_idx][None, :]
        rot_minus = rot6d_batch[2 * joint_idx + 1][None, :]
        err_plus = _orientation_error_vector(rot_plus, target_rot6d[None, :])
        err_minus = _orientation_error_vector(rot_minus, target_rot6d[None, :])
        jacobian[:, joint_idx] = (err_plus - err_minus) / deltas[joint_idx]
    return jacobian


def _evaluate_pose_anchor_state(
    predictor,
    target_pos,
    target_rot6d,
    q_value,
    weighted_position,
    orientation_weight,
    reference_q,
    reference_regularization,
    nominal_q,
    nominal_regularization,
    collision_checker,
    collision_weight,
):
    """统一评估某个关节解的任务误差与综合分数。"""

    q_value = np.asarray(q_value, dtype=np.float32).reshape(7)
    pose_batch = predictor.predict(q_value[None, :])
    tcp_pos, tcp_rot6d = predictor.extract_tcp_pose(pose_batch)
    tcp_pos = tcp_pos[0].astype(np.float32)
    tcp_rot6d = tcp_rot6d[0].astype(np.float32)

    pos_error = (target_pos - tcp_pos).astype(np.float32)
    ori_error_vec = _orientation_error_vector(tcp_rot6d[None, :], target_rot6d[None, :]).astype(np.float32)
    task_error = np.concatenate(
        [
            weighted_position * pos_error,
            np.full(3, float(orientation_weight), dtype=np.float32) * (-ori_error_vec),
        ],
        axis=0,
    )

    score = float(np.dot(task_error, task_error))
    if reference_q is not None and float(reference_regularization) > 0.0:
        score += float(reference_regularization) * float(np.sum((q_value - reference_q) ** 2))
    if nominal_q is not None and float(nominal_regularization) > 0.0:
        score += float(nominal_regularization) * float(np.sum((q_value - nominal_q) ** 2))

    collision_penalty = 0.0
    collision_free = True
    if collision_checker is not None:
        collision_penalty = float(collision_checker.collision_penalty(q_value)[0])
        collision_free = bool(collision_penalty <= float(collision_checker.validity_tolerance))
        score += float(collision_weight) * collision_penalty

    return {
        "q": q_value,
        "tcp_pos": tcp_pos,
        "tcp_rot6d": tcp_rot6d,
        "pos_err": float(np.linalg.norm(pos_error)),
        "ori_err_deg": float(np.degrees(np.linalg.norm(ori_error_vec))),
        "task_error_norm": float(np.linalg.norm(task_error)),
        "score": score,
        "collision_penalty": collision_penalty,
        "collision_free": collision_free,
    }


def _deduplicate_joint_candidates(candidate_qs, atol=1e-5):
    """去重候选关节解，避免多次评估几乎相同的种子。"""

    unique_candidates = []
    for candidate_q in candidate_qs:
        candidate_q = np.asarray(candidate_q, dtype=np.float32).reshape(7)
        if any(np.allclose(candidate_q, existing_q, atol=atol, rtol=0.0) for existing_q in unique_candidates):
            continue
        unique_candidates.append(candidate_q.copy())
    return unique_candidates


def refine_pose_anchor_deterministic(
    predictor,
    target_transform,
    q_mins,
    q_maxs,
    init_q,
    collision_checker=None,
    stage_name: str = "entry",
    nominal_q=None,
):
    """用确定性的 LM/DLS 对采样锚点做局部精修。

    输入:
    - `predictor`: TCP 位姿预测器。
    - `target_transform`: 目标 TCP 齐次变换。
    - `q_mins` / `q_maxs`: 关节上下限。
    - `init_q`: 精修起点，通常是采样 IK 给出的锚点。
    - `collision_checker`: 可选碰撞检查器。
    - `stage_name`: 精修阶段名，对应配置中心中的一组参数。
    - `nominal_q`: 可选零空间参考关节解。

    输出:
    - `refined_q`: 精修后的关节锚点。
    - `debug`: 记录初值、最优值、迭代次数与碰撞状态。
    """

    if stage_name not in POSE_ANCHOR_REFINEMENT_CONFIGS:
        raise ValueError(f"Unknown pose anchor refinement stage: {stage_name}")

    config = dict(POSE_ANCHOR_REFINEMENT_CONFIGS[stage_name])
    q_mins = np.asarray(q_mins, dtype=np.float32)
    q_maxs = np.asarray(q_maxs, dtype=np.float32)
    q_current = np.clip(np.asarray(init_q, dtype=np.float32).reshape(7), q_mins, q_maxs)
    reference_q = q_current.copy()
    nominal_q = None if nominal_q is None else np.asarray(nominal_q, dtype=np.float32).reshape(7)
    target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)

    weighted_position = np.asarray(config["position_weights"], dtype=np.float32).reshape(3)
    orientation_weight = float(config["orientation_weight"])
    finite_difference_eps = float(config["orientation_fd_eps"])
    line_search_scales = tuple(float(scale) for scale in config["line_search_scales"])
    step_clip = float(config["step_clip"])
    damping = float(config["damping"])
    damping_min = float(config["damping_min"])
    damping_max = float(config["damping_max"])
    reference_regularization = float(config["reference_regularization"])
    nominal_regularization = float(config["nominal_regularization"])
    collision_weight = float(config["collision_weight"])
    nullspace_gain = float(config["nullspace_gain"])
    target_pos_tol = float(config["target_pos_tol"])
    target_ori_tol_deg = float(config["target_ori_tol_deg"])

    current_eval = _evaluate_pose_anchor_state(
        predictor=predictor,
        target_pos=target_pos,
        target_rot6d=target_rot6d,
        q_value=q_current,
        weighted_position=weighted_position,
        orientation_weight=orientation_weight,
        reference_q=reference_q,
        reference_regularization=reference_regularization,
        nominal_q=nominal_q,
        nominal_regularization=nominal_regularization,
        collision_checker=collision_checker,
        collision_weight=collision_weight,
    )
    best_eval = dict(current_eval)
    best_valid_eval = dict(current_eval) if current_eval["collision_free"] else None

    for _ in range(int(config["max_iterations"])):
        _, _, pose_jacobian = predictor.compute_tcp_pose_jacobian(q_current)
        position_jacobian = pose_jacobian[:3, :].astype(np.float32)
        orientation_jacobian = _compute_orientation_jacobian(
            predictor=predictor,
            q_now=q_current,
            target_rot6d=target_rot6d,
            q_mins=q_mins,
            q_maxs=q_maxs,
            finite_difference_eps=finite_difference_eps,
        )

        current_task_error = np.concatenate(
            [
                target_pos - current_eval["tcp_pos"],
                -_orientation_error_vector(current_eval["tcp_rot6d"][None, :], target_rot6d[None, :]),
            ],
            axis=0,
        ).astype(np.float32)
        task_jacobian = np.concatenate([position_jacobian, orientation_jacobian], axis=0)
        row_weights = np.concatenate(
            [
                weighted_position,
                np.full(3, orientation_weight, dtype=np.float32),
            ],
            axis=0,
        )
        weighted_jacobian = row_weights[:, None] * task_jacobian
        weighted_error = row_weights * current_task_error

        regularized_matrix = (
            weighted_jacobian @ weighted_jacobian.T
            + (damping ** 2) * np.eye(weighted_jacobian.shape[0], dtype=np.float32)
        )
        damped_pseudoinverse = weighted_jacobian.T @ np.linalg.inv(regularized_matrix)
        delta_q = damped_pseudoinverse @ weighted_error

        if nominal_q is not None and nullspace_gain > 0.0:
            null_projector = np.eye(7, dtype=np.float32) - damped_pseudoinverse @ weighted_jacobian
            delta_q += nullspace_gain * (null_projector @ (nominal_q - q_current))

        delta_q = np.clip(delta_q.astype(np.float32), -step_clip, step_clip)

        candidate_eval = None
        for scale in line_search_scales:
            q_trial = np.clip(q_current + float(scale) * delta_q, q_mins, q_maxs)
            trial_eval = _evaluate_pose_anchor_state(
                predictor=predictor,
                target_pos=target_pos,
                target_rot6d=target_rot6d,
                q_value=q_trial,
                weighted_position=weighted_position,
                orientation_weight=orientation_weight,
                reference_q=reference_q,
                reference_regularization=reference_regularization,
                nominal_q=nominal_q,
                nominal_regularization=nominal_regularization,
                collision_checker=collision_checker,
                collision_weight=collision_weight,
            )
            if candidate_eval is None or trial_eval["score"] < candidate_eval["score"]:
                candidate_eval = trial_eval

        if candidate_eval is None:
            break

        if candidate_eval["score"] + 1e-8 < current_eval["score"]:
            q_current = candidate_eval["q"].copy()
            current_eval = candidate_eval
            damping = max(damping_min, damping * 0.75)
        else:
            damping = min(damping_max, damping * 1.8)
            if damping >= damping_max:
                break
            continue

        if current_eval["score"] < best_eval["score"]:
            best_eval = dict(current_eval)
        if current_eval["collision_free"]:
            if best_valid_eval is None or current_eval["score"] < best_valid_eval["score"]:
                best_valid_eval = dict(current_eval)

        if current_eval["pos_err"] <= target_pos_tol and current_eval["ori_err_deg"] <= target_ori_tol_deg:
            break

    final_eval = best_valid_eval if best_valid_eval is not None else best_eval
    return final_eval["q"].astype(np.float32), {
        "best_pos_err": float(final_eval["pos_err"]),
        "best_ori_err_deg": float(final_eval["ori_err_deg"]),
        "task_error_norm": float(final_eval["task_error_norm"]),
        "collision_penalty": float(final_eval["collision_penalty"]),
        "collision_free": bool(final_eval["collision_free"]),
        "init_pos_err": float(best_eval["pos_err"] if best_valid_eval is None else current_eval["pos_err"]),
        "start_pos_err": float(_evaluate_pose_anchor_state(
            predictor=predictor,
            target_pos=target_pos,
            target_rot6d=target_rot6d,
            q_value=reference_q,
            weighted_position=weighted_position,
            orientation_weight=orientation_weight,
            reference_q=reference_q,
            reference_regularization=reference_regularization,
            nominal_q=nominal_q,
            nominal_regularization=nominal_regularization,
            collision_checker=collision_checker,
            collision_weight=collision_weight,
        )["pos_err"]),
        "start_ori_err_deg": float(_evaluate_pose_anchor_state(
            predictor=predictor,
            target_pos=target_pos,
            target_rot6d=target_rot6d,
            q_value=reference_q,
            weighted_position=weighted_position,
            orientation_weight=orientation_weight,
            reference_q=reference_q,
            reference_regularization=reference_regularization,
            nominal_q=nominal_q,
            nominal_regularization=nominal_regularization,
            collision_checker=collision_checker,
            collision_weight=collision_weight,
        )["ori_err_deg"]),
        "iterations": int(config["max_iterations"]),
        "stage_name": stage_name,
    }


def solve_high_precision_pose_ik(
    predictor,
    target_transform,
    q_mins,
    q_maxs,
    init_q,
    collision_checker=None,
    candidate_qs=None,
):
    """求解目标 TCP 位姿的高精度可行关节解。

    输入:
    - `predictor`: TCP 位姿预测器。
    - `target_transform`: 目标 TCP 齐次变换矩阵。
    - `q_mins` / `q_maxs`: 关节上下限。
    - `init_q`: 主种子，一般可传当前关节解或 RRT 终点解。
    - `collision_checker`: 可选碰撞检查器。
    - `candidate_qs`: 额外候选种子，用于多初值高精度 IK 搜索。

    输出:
    - `best_q`: 命中目标 TCP 位姿更精确的可行关节解。
    - `debug`: 多初值搜索、精修和最终选择的调试信息。
    """

    q_mins = np.asarray(q_mins, dtype=np.float32)
    q_maxs = np.asarray(q_maxs, dtype=np.float32)
    seed_candidates = [np.asarray(init_q, dtype=np.float32).reshape(7)]
    if candidate_qs is not None:
        for candidate_q in candidate_qs:
            if candidate_q is None:
                continue
            seed_candidates.append(np.asarray(candidate_q, dtype=np.float32).reshape(7))
    seed_candidates = _deduplicate_joint_candidates(seed_candidates)
    target_pos, target_rot6d = transform_to_pos_rot6d(target_transform)

    scoring_config = POSE_ANCHOR_REFINEMENT_CONFIGS["precision"]
    scoring_weights = np.asarray(scoring_config["position_weights"], dtype=np.float32).reshape(3)
    scoring_orientation_weight = float(scoring_config["orientation_weight"])

    best_eval = None
    best_debug = None
    candidate_summaries = []
    pipeline_stages = ("entry", "refine_close", "refine_final", "precision")

    for seed_index, seed_q in enumerate(seed_candidates):
        # 管线 1：直接从当前种子做逐级 LM 精修。
        direct_q = np.clip(seed_q.copy(), q_mins, q_maxs)
        direct_stage_debugs = []
        for stage_name in pipeline_stages:
            direct_q, stage_debug = refine_pose_anchor_deterministic(
                predictor=predictor,
                target_transform=target_transform,
                q_mins=q_mins,
                q_maxs=q_maxs,
                init_q=direct_q,
                collision_checker=collision_checker,
                stage_name=stage_name,
                nominal_q=seed_q,
            )
            direct_stage_debugs.append({"stage": stage_name, **stage_debug})

        direct_eval = _evaluate_pose_anchor_state(
            predictor=predictor,
            target_pos=target_pos,
            target_rot6d=target_rot6d,
            q_value=direct_q,
            weighted_position=scoring_weights,
            orientation_weight=scoring_orientation_weight,
            reference_q=seed_q,
            reference_regularization=0.0,
            nominal_q=None,
            nominal_regularization=0.0,
            collision_checker=collision_checker,
            collision_weight=float(scoring_config["collision_weight"]),
        )
        candidate_summaries.append(
            {
                "seed_index": int(seed_index),
                "pipeline": "direct_refine",
                "best_pos_err": float(direct_eval["pos_err"]),
                "best_ori_err_deg": float(direct_eval["ori_err_deg"]),
                "collision_free": bool(direct_eval["collision_free"]),
            }
        )
        if best_eval is None or (
            (direct_eval["collision_free"] and not best_eval["collision_free"])
            or (
                direct_eval["collision_free"] == best_eval["collision_free"]
                and direct_eval["score"] < best_eval["score"]
            )
        ):
            best_eval = direct_eval
            best_debug = {
                "seed_index": int(seed_index),
                "pipeline": "direct_refine",
                "stages": direct_stage_debugs,
            }

        # 管线 2：先用高精度采样 IK 搜索，再做逐级 LM 精修。
        sampled_q, sampled_debug = solve_pose_anchor_candidate(
            predictor=predictor,
            target_transform=target_transform,
            q_mins=q_mins,
            q_maxs=q_maxs,
            init_q=seed_q,
            collision_checker=collision_checker,
            stage_name="precision",
        )
        sampled_refined_q = sampled_q.copy()
        sampled_stage_debugs = [{"stage": "precision_search", **sampled_debug}]
        for stage_name in ("refine_final", "precision"):
            sampled_refined_q, stage_debug = refine_pose_anchor_deterministic(
                predictor=predictor,
                target_transform=target_transform,
                q_mins=q_mins,
                q_maxs=q_maxs,
                init_q=sampled_refined_q,
                collision_checker=collision_checker,
                stage_name=stage_name,
                nominal_q=sampled_q,
            )
            sampled_stage_debugs.append({"stage": stage_name, **stage_debug})

        sampled_eval = _evaluate_pose_anchor_state(
            predictor=predictor,
            target_pos=target_pos,
            target_rot6d=target_rot6d,
            q_value=sampled_refined_q,
            weighted_position=scoring_weights,
            orientation_weight=scoring_orientation_weight,
            reference_q=sampled_q,
            reference_regularization=0.0,
            nominal_q=None,
            nominal_regularization=0.0,
            collision_checker=collision_checker,
            collision_weight=float(scoring_config["collision_weight"]),
        )
        candidate_summaries.append(
            {
                "seed_index": int(seed_index),
                "pipeline": "search_refine",
                "best_pos_err": float(sampled_eval["pos_err"]),
                "best_ori_err_deg": float(sampled_eval["ori_err_deg"]),
                "collision_free": bool(sampled_eval["collision_free"]),
            }
        )
        if best_eval is None or (
            (sampled_eval["collision_free"] and not best_eval["collision_free"])
            or (
                sampled_eval["collision_free"] == best_eval["collision_free"]
                and sampled_eval["score"] < best_eval["score"]
            )
        ):
            best_eval = sampled_eval
            best_debug = {
                "seed_index": int(seed_index),
                "pipeline": "search_refine",
                "stages": sampled_stage_debugs,
            }

    if best_eval is None or best_debug is None:
        raise RuntimeError("High-precision pose IK failed to produce any candidate.")

    return best_eval["q"].astype(np.float32), {
        "best_pos_err": float(best_eval["pos_err"]),
        "best_ori_err_deg": float(best_eval["ori_err_deg"]),
        "collision_free": bool(best_eval["collision_free"]),
        "collision_penalty": float(best_eval["collision_penalty"]),
        "pipeline": str(best_debug["pipeline"]),
        "seed_index": int(best_debug["seed_index"]),
        "stages": list(best_debug["stages"]),
        "seed_count": int(len(seed_candidates)),
        "candidates": candidate_summaries,
    }


def solve_pose_anchor_with_refinement(
    predictor,
    target_transform,
    q_mins,
    q_maxs,
    init_q,
    collision_checker,
    stage_name: str,
):
    """先做采样锚点搜索，再做确定性 LM 精修。"""

    sampled_q, sampled_debug = solve_pose_anchor_candidate(
        predictor=predictor,
        target_transform=target_transform,
        q_mins=q_mins,
        q_maxs=q_maxs,
        init_q=init_q,
        collision_checker=collision_checker,
        stage_name=stage_name,
    )
    refined_q, refined_debug = refine_pose_anchor_deterministic(
        predictor=predictor,
        target_transform=target_transform,
        q_mins=q_mins,
        q_maxs=q_maxs,
        init_q=sampled_q,
        collision_checker=collision_checker,
        stage_name=stage_name,
        nominal_q=sampled_q,
    )
    return refined_q, {
        "sampled": sampled_debug,
        "refined": refined_debug,
    }

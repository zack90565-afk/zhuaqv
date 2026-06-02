# 当前抓取流程时序图

本文档对应当前代码结构：

- 入口脚本：[run_mug_grasp.py](../run_mug_grasp.py)
- 执行入口：[openarm_control/grasp/execution.py](../openarm_control/grasp/execution.py)
- 状态机主体：[openarm_control/grasp/pipeline.py](../openarm_control/grasp/pipeline.py)
- 原子动作：[openarm_control/grasp/actions.py](../openarm_control/grasp/actions.py)

## 总流程

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif", "fontSize": "22px", "primaryColor": "#EAF2FF", "primaryBorderColor": "#1D4ED8", "primaryTextColor": "#111827", "secondaryColor": "#FEF3C7", "tertiaryColor": "#F9FAFB", "lineColor": "#1F2937", "noteBkgColor": "#FEF3C7", "noteTextColor": "#111827", "actorBkg": "#DBEAFE", "actorBorder": "#1D4ED8", "actorTextColor": "#111827", "activationBkgColor": "#DBEAFE", "activationBorderColor": "#1D4ED8", "sequenceNumberColor": "#FFFFFF"}, "sequence": {"mirrorActors": true, "messageFontSize": 22, "actorFontSize": 23, "noteFontSize": 22, "messageFontWeight": "bold", "actorFontWeight": "bold"}}}%%
sequenceDiagram
    autonumber
    actor User as 用户<br/>命令行
    participant CLI as run_mug_grasp.py<br/>命令入口
    participant Constraints as constraints.py<br/>约束形成
    participant Estimation as estimation.py<br/>抓取预估
    participant SceneTargets as scene_targets.py<br/>目标场景生成
    participant Execution as execution.py<br/>抓取执行入口
    participant Pipeline as pipeline.py<br/>抓取状态机
    participant Recorder as TrajectoryRecorder<br/>轨迹记录

    User->>CLI: python run_mug_grasp.py [--scene-dir ...]
    CLI->>CLI: parse_args(argv)

    CLI->>Constraints: build_grasp_run_spec(args)
    Constraints->>Constraints: resolve_scene_dir()
    Constraints->>Constraints: infer_base_scene()
    Constraints->>Constraints: resolve_tcp_pose_path()
    Constraints->>Constraints: build_output_scene_path()
    Constraints-->>CLI: GraspRunSpec

    CLI->>Estimation: estimate_grasp_target(run_spec)
    Estimation->>Estimation: load_grasp_pose()
    Estimation->>Estimation: build_pregrasp_pose()
    Estimation->>Estimation: apply_tcp_axis_mapping()
    Estimation-->>CLI: GraspTargetSpec

    CLI->>SceneTargets: generate_target_scene(run_spec, target_spec)
    SceneTargets->>SceneTargets: 添加 tcp/pregrasp 可视化 body
    SceneTargets->>SceneTargets: 添加隐藏控制目标 body
    SceneTargets->>SceneTargets: patch_left_gripper_position_actuators()
    SceneTargets-->>CLI: generated_scene_path

    CLI->>CLI: build_execution_config(run_spec, generated_scene)
    CLI->>Execution: execute_grasp(config)
    Execution->>Pipeline: run_pipeline(config)

    opt 记录轨迹
        Pipeline->>Recorder: build_trajectory_output_path()
        Pipeline->>Recorder: capture(initial_state)
    end

    Pipeline->>Pipeline: 执行抓取状态机
    Pipeline-->>Execution: GraspExecutionResult
    Execution-->>CLI: GraspExecutionResult
    CLI-->>User: 控制台输出结果和 trajectory_path
```

## 状态机初始化与主循环

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif", "fontSize": "22px", "primaryColor": "#EAF2FF", "primaryBorderColor": "#1D4ED8", "primaryTextColor": "#111827", "secondaryColor": "#FEF3C7", "tertiaryColor": "#F9FAFB", "lineColor": "#1F2937", "noteBkgColor": "#FEF3C7", "noteTextColor": "#111827", "actorBkg": "#DBEAFE", "actorBorder": "#1D4ED8", "actorTextColor": "#111827", "activationBkgColor": "#DBEAFE", "activationBorderColor": "#1D4ED8", "sequenceNumberColor": "#FFFFFF"}, "sequence": {"mirrorActors": true, "messageFontSize": 22, "actorFontSize": 23, "noteFontSize": 22, "messageFontWeight": "bold", "actorFontWeight": "bold"}}}%%
sequenceDiagram
    autonumber
    participant Pipeline as pipeline.py<br/>抓取状态机
    participant Solver as MPPIPoseSolver<br/>位姿求解器
    participant InnerLoop as computed_torque.py<br/>机械臂内环
    participant Gripper as gripper.py<br/>夹爪控制器
    participant Recorder as TrajectoryRecorder<br/>轨迹记录
    participant Viewer as MuJoCo Viewer<br/>实时显示

    Pipeline->>Solver: 初始化 MuJoCo model/data 和求解器
    Pipeline->>InnerLoop: 初始化机械臂内环控制器
    Pipeline->>Gripper: 初始化夹爪控制器
    Pipeline->>Solver: 读取 pregrasp_control_target_pose
    Pipeline->>Solver: 读取 tcp_control_target_pose
    Pipeline->>Solver: set_target_transform(pregrasp)

    opt record_trajectory=True
        Pipeline->>Recorder: 创建本次运行 trajectory.npz/csv 路径
        Pipeline->>Recorder: capture(initial_state)
    end

    opt headless=False
        Pipeline->>Viewer: launch_passive(model, data)
        Pipeline->>Viewer: set_viewer_overlay()
    end

    loop 主控制循环，直到收敛、失败或 viewer 关闭
        Pipeline->>Solver: get_current_q()
        Pipeline->>Solver: get_current_tcp_transform()
        Pipeline->>Pipeline: 计算当前 TCP 位置误差和姿态误差
        Pipeline->>Pipeline: 根据 phase_name 分发到对应阶段
    end
    alt converged=True
        Pipeline->>Pipeline: 进入结束保存流程
    else failure_reason 不为空或 viewer 关闭
        Pipeline->>Pipeline: 进入失败收尾流程
    end
```

## 阶段一：预抓取对齐

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif", "fontSize": "22px", "primaryColor": "#EAF2FF", "primaryBorderColor": "#1D4ED8", "primaryTextColor": "#111827", "secondaryColor": "#FEF3C7", "tertiaryColor": "#F9FAFB", "lineColor": "#1F2937", "noteBkgColor": "#FEF3C7", "noteTextColor": "#111827", "actorBkg": "#DBEAFE", "actorBorder": "#1D4ED8", "actorTextColor": "#111827", "activationBkgColor": "#DBEAFE", "activationBorderColor": "#1D4ED8", "sequenceNumberColor": "#FFFFFF"}, "sequence": {"mirrorActors": true, "messageFontSize": 22, "actorFontSize": 23, "noteFontSize": 22, "messageFontWeight": "bold", "actorFontWeight": "bold"}}}%%
sequenceDiagram
    autonumber
    participant Pipeline as pipeline.py<br/>预抓取阶段
    participant Solver as MPPIPoseSolver<br/>位姿求解器
    participant MPPI as mppi.py<br/>采样优化器
    participant PINNIK as ik.py<br/>PINN局部IK
    participant Actions as actions.py<br/>原子动作
    participant InnerLoop as computed_torque.py<br/>机械臂内环
    participant Recorder as TrajectoryRecorder<br/>轨迹记录
    participant Viewer as MuJoCo Viewer<br/>实时显示

    Pipeline->>Solver: get_current_q()
    Pipeline->>Solver: get_current_tcp_transform()
    Pipeline->>Pipeline: 计算 current_pos_err/current_ori_err_deg

    alt 接近预抓取目标且姿态误差较小
        Pipeline->>PINNIK: solve_local_pose_target_q(q_current)
        PINNIK-->>Pipeline: q_local_refine
        Pipeline->>Solver: joint_motion_collision_metrics(q_current, q_local_refine)
        alt 局部 IK 路径安全
            Pipeline->>Actions: move_to_joint_target(q_local_refine)
        else 局部 IK 路径不安全
            Pipeline->>MPPI: plan_next_joint_target(q_current)
            MPPI-->>Pipeline: q_next, debug
            Pipeline->>Actions: move_to_joint_target(q_next)
        end
    else 距离预抓取目标较远
        Pipeline->>MPPI: plan_next_joint_target(q_current)
        MPPI-->>Pipeline: q_next, debug
        Pipeline->>Actions: move_to_joint_target(q_next)
    end

    Actions->>InnerLoop: step_to_joint_target(target_q, command_dt)
    InnerLoop-->>Recorder: capture(phase, qpos/qvel, err, debug)
    InnerLoop-->>Viewer: sync overlay
    Pipeline->>Pipeline: 检查 strict_tolerance 和 plateau_accept
    alt 连续满足切换条件
        Pipeline->>Pipeline: phase = gripper_open，hold_q = current_q
        Pipeline-->>Pipeline: 预抓取阶段结束，进入 gripper_open
    else stage_step > max_steps
        Pipeline->>Pipeline: failure_reason = pregrasp_align_timeout
        Pipeline-->>Pipeline: 预抓取阶段失败，进入收尾流程
    end
```

## 阶段二三：打开夹爪并下降到抓取位姿

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif", "fontSize": "22px", "primaryColor": "#EAF2FF", "primaryBorderColor": "#1D4ED8", "primaryTextColor": "#111827", "secondaryColor": "#FEF3C7", "tertiaryColor": "#F9FAFB", "lineColor": "#1F2937", "noteBkgColor": "#FEF3C7", "noteTextColor": "#111827", "actorBkg": "#DBEAFE", "actorBorder": "#1D4ED8", "actorTextColor": "#111827", "activationBkgColor": "#DBEAFE", "activationBorderColor": "#1D4ED8", "sequenceNumberColor": "#FFFFFF"}, "sequence": {"mirrorActors": true, "messageFontSize": 22, "actorFontSize": 23, "noteFontSize": 22, "messageFontWeight": "bold", "actorFontWeight": "bold"}}}%%
sequenceDiagram
    autonumber
    participant Pipeline as pipeline.py<br/>抓取状态机
    participant Solver as MPPIPoseSolver<br/>位姿求解器
    participant MPPI as mppi.py<br/>采样优化器
    participant PINNIK as ik.py<br/>PINN局部IK
    participant Gripper as gripper.py<br/>夹爪控制器
    participant Actions as actions.py<br/>原子动作
    participant InnerLoop as computed_torque.py<br/>机械臂内环
    participant Recorder as TrajectoryRecorder<br/>轨迹记录

    Note over Pipeline,Recorder: gripper_open 阶段
    Pipeline->>Actions: hold_arm_at_q(hold_q, open_gripper)
    Actions->>Gripper: set_fully_open()
    Actions->>InnerLoop: step_to_joint_target(hold_q, command_dt)
    InnerLoop-->>Recorder: capture(gripper_open)
    Pipeline->>Gripper: get_aperture(), get_joint_state()
    alt 开口接近最大且手指速度稳定
        Pipeline->>Pipeline: phase = descent_to_grasp
        Pipeline->>Solver: set_target_transform(descent_command_transform)
        Pipeline->>Solver: clear_target_joint(reset_nominal=True)
    else gripper_open_max_steps 超时
        Pipeline->>Pipeline: failure_reason = gripper_open_timeout
    end

    Note over Pipeline,Recorder: descent_to_grasp 阶段
    Pipeline->>Pipeline: build_limited_cartesian_step_target(pregrasp -> grasp)
    Pipeline->>Solver: set_target_transform(descent_command_transform)
    alt 接近当前笛卡尔小目标
        Pipeline->>PINNIK: solve_local_pose_target_q(q_current)
        PINNIK-->>Pipeline: q_next
        alt 局部 IK 有效移动
            Pipeline->>Actions: move_to_joint_target(q_next, open_gripper)
        else 局部 IK 基本不动
            Pipeline->>MPPI: plan_next_joint_target(q_current)
            MPPI-->>Pipeline: q_next, debug
            Pipeline->>Actions: move_to_joint_target(q_next, open_gripper)
        end
    else 尚未接近当前笛卡尔小目标
        Pipeline->>MPPI: plan_next_joint_target(q_current)
        MPPI-->>Pipeline: q_next, debug
        Pipeline->>Actions: move_to_joint_target(q_next, open_gripper)
    end
    Actions->>Gripper: set_fully_open()
    Actions->>InnerLoop: step_to_joint_target(target_q, command_dt)
    InnerLoop-->>Recorder: capture(descent_to_grasp)
    Pipeline->>Pipeline: 检查 descent_progress 和最终抓取误差
    alt descent_progress=1 且误差连续达标
        Pipeline->>Pipeline: phase = gripper_close，hold_q = current_q
        Pipeline-->>Pipeline: 下降阶段结束，进入 gripper_close
    else descent_max_steps 超时
        Pipeline->>Pipeline: failure_reason = descent_to_grasp_timeout
        Pipeline-->>Pipeline: 下降阶段失败，进入收尾流程
    end
```

## 阶段四五：闭合夹爪并抬升

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif", "fontSize": "22px", "primaryColor": "#EAF2FF", "primaryBorderColor": "#1D4ED8", "primaryTextColor": "#111827", "secondaryColor": "#FEF3C7", "tertiaryColor": "#F9FAFB", "lineColor": "#1F2937", "noteBkgColor": "#FEF3C7", "noteTextColor": "#111827", "actorBkg": "#DBEAFE", "actorBorder": "#1D4ED8", "actorTextColor": "#111827", "activationBkgColor": "#DBEAFE", "activationBorderColor": "#1D4ED8", "sequenceNumberColor": "#FFFFFF"}, "sequence": {"mirrorActors": true, "messageFontSize": 22, "actorFontSize": 23, "noteFontSize": 22, "messageFontWeight": "bold", "actorFontWeight": "bold"}}}%%
sequenceDiagram
    autonumber
    participant Pipeline as pipeline.py<br/>抓取状态机
    participant Solver as MPPIPoseSolver<br/>位姿求解器
    participant MPPI as mppi.py<br/>采样优化器
    participant PINNIK as ik.py<br/>PINN局部IK
    participant Gripper as gripper.py<br/>夹爪控制器
    participant Actions as actions.py<br/>原子动作
    participant InnerLoop as computed_torque.py<br/>机械臂内环
    participant Attachment as utils.py<br/>刚性附着
    participant Recorder as TrajectoryRecorder<br/>轨迹记录

    Note over Pipeline,Recorder: gripper_close 阶段
    Pipeline->>Pipeline: 逐步减小 gripper_close_target_aperture
    Pipeline->>Actions: hold_arm_at_q(hold_q, set_gripper_aperture)
    Actions->>Gripper: set_aperture_target(target_aperture)
    Actions->>InnerLoop: step_to_joint_target(hold_q, command_dt)
    InnerLoop-->>Recorder: capture(gripper_close)
    Pipeline->>Gripper: get_aperture(), get_joint_state()
    alt 闭合到最小开口或接触稳定
        opt lift_after_grasp=True
            Pipeline->>Attachment: make_body_attachment(body_name, tcp_transform)
            Pipeline->>Pipeline: phase = lift_after_grasp
        end
    else gripper_close_max_steps 超时
        Pipeline->>Pipeline: failure_reason = gripper_close_timeout
    end

    Note over Pipeline,Recorder: lift_after_grasp 阶段
    Pipeline->>Pipeline: build_limited_cartesian_step_target(current -> +Z lift)
    Pipeline->>Solver: set_target_transform(lift_command_transform)
    alt 接近当前抬升小目标
        Pipeline->>PINNIK: solve_local_pose_target_q(q_current)
        PINNIK-->>Pipeline: q_next
    else 尚未接近当前抬升小目标
        Pipeline->>MPPI: plan_next_joint_target(q_current)
        MPPI-->>Pipeline: q_next, debug
    end
    Pipeline->>Actions: move_to_joint_target(q_next, close_gripper)
    Actions->>Gripper: set_fully_closed()
    Actions->>InnerLoop: step_to_joint_target(target_q, command_dt)
    InnerLoop->>Attachment: enforce_body_attachment()
    InnerLoop-->>Recorder: capture(lift_after_grasp)
    Pipeline->>Pipeline: 检查 lift_progress 和抬升终点误差
    alt lift_progress=1 且误差连续达标
        Pipeline->>Pipeline: converged = True，break
        Pipeline-->>Pipeline: 抬升阶段结束，进入保存结果流程
    else lift_max_steps 超时
        Pipeline->>Pipeline: failure_reason = lift_after_grasp_timeout
        Pipeline-->>Pipeline: 抬升阶段失败，进入收尾流程
    end
```

## 结束保存与资源释放

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif", "fontSize": "22px", "primaryColor": "#EAF2FF", "primaryBorderColor": "#1D4ED8", "primaryTextColor": "#111827", "secondaryColor": "#FEF3C7", "tertiaryColor": "#F9FAFB", "lineColor": "#1F2937", "noteBkgColor": "#FEF3C7", "noteTextColor": "#111827", "actorBkg": "#DBEAFE", "actorBorder": "#1D4ED8", "actorTextColor": "#111827", "activationBkgColor": "#DBEAFE", "activationBorderColor": "#1D4ED8", "sequenceNumberColor": "#FFFFFF"}, "sequence": {"mirrorActors": true, "messageFontSize": 22, "actorFontSize": 23, "noteFontSize": 22, "messageFontWeight": "bold", "actorFontWeight": "bold"}}}%%
sequenceDiagram
    autonumber
    participant Pipeline as pipeline.py<br/>抓取状态机
    participant Solver as MPPIPoseSolver<br/>位姿求解器
    participant Recorder as TrajectoryRecorder<br/>轨迹记录
    participant Analysis as analysis/plot_mppi_run_metrics.py<br/>曲线生成
    participant Viewer as MuJoCo Viewer<br/>实时显示
    participant Result as GraspExecutionResult<br/>执行结果

    Pipeline->>Solver: get_current_tcp_transform()
    Pipeline->>Solver: get_current_q()
    Pipeline->>Pipeline: 打印 converged/final_phase/final_pos_err/final_ori_err_deg
    opt record_trajectory=True
        Pipeline->>Recorder: save()
        Recorder-->>Pipeline: trajectory.npz / tracking.csv
        Pipeline->>Analysis: generate_mppi_tracking_plot(csv)
        Pipeline->>Analysis: generate_pregrasp_cost_plot(csv)
    end
    opt headless=False
        Pipeline->>Viewer: close()
    end
    Pipeline->>Solver: close()
    Pipeline-->>Result: 返回 GraspExecutionResult
```

## 阶段切换条件

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Noto Sans CJK SC, Microsoft YaHei, Arial, sans-serif", "fontSize": "24px", "primaryColor": "#EAF2FF", "primaryBorderColor": "#1D4ED8", "primaryTextColor": "#111827", "secondaryColor": "#FEF3C7", "tertiaryColor": "#F9FAFB", "lineColor": "#111827", "mainBkg": "#EAF2FF", "nodeBorder": "#1D4ED8", "clusterBkg": "#F9FAFB", "clusterBorder": "#334155", "edgeLabelBackground": "#FFFFFF"}}}%%
stateDiagram-v2
    [*] --> pregrasp_align
    pregrasp_align --> gripper_open: strict_tolerance连续达标 或 plateau接受
    pregrasp_align --> failed: max_steps 超时

    gripper_open --> descent_to_grasp: 夹爪开口接近最大 且手指速度稳定
    gripper_open --> failed: gripper_open_max_steps 超时

    descent_to_grasp --> gripper_close: descent_progress=1 且最终抓取误差连续达标
    descent_to_grasp --> failed: descent_max_steps 超时

    gripper_close --> lift_after_grasp: 闭合到最小开口 或接触稳定
    gripper_close --> failed: gripper_close_max_steps 超时

    lift_after_grasp --> success: lift_progress=1 且抬升终点误差连续达标
    lift_after_grasp --> failed: lift_max_steps 超时

    success --> [*]
    failed --> [*]
```

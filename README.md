# MC02-Infantry-RL

轮腿平衡步兵全车与底盘 URDF 描述包、MuJoCo 3.4 闭链无气弹簧（`0 N`）与 20 导轮物理模型（`v4-6dof`）、五地形强化学习训练工程及实车部署模型仓库，作为 `MC02-Infantry` 步兵主仓库的 `rl` 子模块维护。

## 训练待办（2026-12-16）

- [ ] **补做倒地后自主起身训练。** 当前尚未进行起身专项训练。站立平衡测试通过不代表能从倒地姿态恢复。后续需单独记录起身训练与仿真评估结果，并在此链接对应报告。

## 目录结构

- `balance_full_vehicle_description/`：包含 17 连杆整车 + **6 根同轴导轮轴 / 20 颗被动滚动导轮**（平衡底盘、双轴云台、弹舱供弹总成、六寸充气轮胎，已移除 NUC 及支架）ROS 2 URDF、MuJoCo 五地形仿真（`nq=29, nv=28, nbody=24, nu=8`）、无气弹簧 PPO + 特权历史编码器 + 世界模型训练套件、平静版 `v3` 原生 MuJoCo 实时可视化组件与 `v4-6dof` 冠军权重
- `balance_chassis_description/`：包含 15 连杆纯底盘 ROS 2 URDF、RViz 闭链关节滑块预览节点以及底盘站立与多地形基线训练工程

## 整车物理与执行器参数（`v4-6dof` 无气弹簧 20 导轮版）

| 模块 | 参数规格 |
| --- | --- |
| 整车总质量 | `15.971 kg`（已做 `-0.232 kg` 车体质量补偿以对冲 20 颗导轮质量） |
| 被动滚动导轮（20 颗 / 6 轴） | 飞坡导轮 `Ø40×10` × 4 颗（`A6/A1`）；中部腹部导轮 `Ø30×10` × 8 颗（`A4/A3`）；前下部与后下部导轮 `Ø30×10` × 8 颗（`A5/A2`），以 6 根自由旋转同轴合页 `gw_axle_a1..a6` 承载，底盘下缘碰撞箱内缩至 `z = -138.0 mm` 消除挂坎 |
| 髋关节电机 | 4 台小米铁蛋一代电机（单台 `0.560 kg`，额定 `24 V`，峰值 `32.0 N·m`，仿真限幅 `26.0 N·m`，最高转速 `220 rpm`，外置 `20T` 链传动比 `1`） |
| 驱动轮总成 | 2 台大疆 `M3508` 配 `15.8` 传动比港科 26 开源减速箱（轮端仿真限幅 `4.2 N·m`，空载约 `61.35 rad/s`）与半径 `0.075 m` 六寸充气轮胎 |
| 悬架气弹簧 | **`0.0 N`（已移除气弹簧助力，仅靠 4 个髋关节电机维持全工况平衡与越障）** |
| 云台双轴 | `gimbal_yaw` 连续旋转轴与承载发射机构、摩擦轮、相机及 IMU 的 `gimbal_pitch` 俯仰轴 |
| 推理与控制周期 | 物理积分 `500 Hz`，策略推理 `50 Hz`（`control_dt = 0.02 s`），输入 `145` 维（`29` 维本体与云台观测叠 `5` 帧），特权评价器 `156` 维，输出 `6` 维（四髋加两轮） |

## 五地形盲测指标（`v4_20guide_wheels_6dof` 最优权重 · `0 N` 气弹簧）

`balance_full_vehicle_description/training_results_full_vehicle/` 收录了 `v4_20guide_wheels_6dof` 第 `960` 轮更新（`31,457,280` 步）胜出检查点在 **全随机化 `DR = 1.000`、纯盲攀爬 `CTBC = 0.0`、3 秒严格防停滞 `stall_fail`** 下的 40 回合五地形盲测成绩：平均回合回报 **`525.64`**，总通过率 **`95.0% (38/40)`**，平均存活时长 **`9.80 s`**（满分 `10.00 s`），平均速度误差 **`0.1045 m/s`**，角速度误差 `0.2384`，高度误差 `2.74 cm`（求解器报错 `0`）；后续 `#960–#1020` 连续 5 轮全随机化评估全部稳定高于 `500` 分（200 局均分 `514.50`、`flat/slopes/mixed = 114/114 (100%)`）。

| 地形分区 | 回合数 | 通关率 |
| --- | --- | --- |
| `flat` 平地 | 8 | `100.0%` |
| `slopes` 双向陡坡与侧倾桥 | 9 | `100.0%` |
| `steps` 台阶、金字塔阶梯与搓板路 | 8 | `87.5%` |
| `rough` 连续起伏高度场 | 9 | `88.9%` |
| `mixed` 高地堡垒与坡阶复合天桥 | 6 | `100.0%` |
| 五场景综合（`#960` 冠军） | 40 | `95.0%` |

## 部署模型与大文件说明

- `balance_full_vehicle_description/training_results_full_vehicle/actor_best.onnx` 为 RDK X5 部署用 float32 ONNX 策略模型（与 TorchScript 最大绝对误差 `1.490e-7`）
- `balance_full_vehicle_description/training_results_full_vehicle/actor_best.jit.pt` 为 TorchScript 策略模型
- `balance_full_vehicle_description/training_results_full_vehicle/best.pt` 为精简可续训检查点（`6.22 MB`，含完整 `model` / `optimizer` / `obs_rms` / `priv_rms`、`step=31457280, iter=960`）
- `balance_full_vehicle_description/live_gui_assets/` 为原生 MuJoCo 优先的平静版 `v3` JupyterLab 实时监控面板（支持全屏无遮挡门户渲染与 `双视窗`）
- 3 个超过 `50 MB` 的原始高精度 RViz CAD 网格通过 Git LFS 托管，MuJoCo 物理仿真使用的 `meshes_visual/*.stl`、`meshes/guide_wheel_*.stl` 与全部 `.onnx`、`.pt` 权重均直接存入常规 Git 对象，无 LFS 环境克隆后可直接运行仿真与推理

## 快速运行

```bash
cd balance_full_vehicle_description
python simulation/scene_generator_full.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u training/train_full_vehicle.py \
  --model simulation/balance_full_multiscene.xml \
  --out runs/v4_20guide_wheels_6dof \
  --resume training_results_full_vehicle/best.pt \
  --device cuda --num-envs 1024 --threads 12 --horizon 32 --minibatch 8192 --epochs 8 \
  --gas-spring-force 0.0 --hip-span 0.35 --arch history_encoder --symmetry-aug \
  --aux-world-model --steps 38000000
```

## 研究与工程文档（`docs/`）与完整大权重（GitHub Release）

- **导轮 CAD 与物理规范**：[docs/guide_wheels_cad_spec.md](docs/guide_wheels_cad_spec.md)、[docs/guide_wheels_sjtu_notes.md](docs/guide_wheels_sjtu_notes.md)、[装配校验对比图](docs/images/guide_wheels_fit_check.png)
- **论文调研、开源对标与全过程训练日志**：[docs/v3_research_and_design.md](docs/v3_research_and_design.md)、[docs/opensource_rl_benchmarks.md](docs/opensource_rl_benchmarks.md)、[docs/paper_solutions_v3_3.md](docs/paper_solutions_v3_3.md)、[docs/training_strategy_log.md](docs/training_strategy_log.md)
- **平静版 `v3` HUD 设计规范与离线预览**：[docs/UI_MASTER_SPEC.md](docs/UI_MASTER_SPEC.md)、[docs/ds5_design_system_audit.md](docs/ds5_design_system_audit.md)、[离线静态预览 HTML](docs/ui_preview/mc02_rl_hud_preview.html)、[L40 双视窗实拍图](docs/images/l40_v4_live_dashboard_champ.png)
- **完整含世界模型优化器大权重（~815 MB）**：因单文件超出 Git 常规对象建议上限，第三阶段 `v4-6dof` 完整 `best.pt`（`815 MB`）与第二阶段 `v3.4`（无导轮 `97.5%` 备份）完整 `best.pt` 已统一托管于 GitHub Release [`v4-6dof-champ`](https://github.com/34fdsf232sa/MC02-Infantry-RL/releases/tag/v4-6dof-champ) 并附带 `RELEASE_SHA256SUMS.txt` 校验表。

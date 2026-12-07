# MC02-Infantry-RL

轮腿平衡步兵全车与底盘 URDF 描述包、MuJoCo 3.4 闭链气弹簧物理模型、五地形强化学习训练工程及实车部署模型仓库，作为 `MC02-Infantry` 步兵主仓库的子仓库维护。

## 目录结构

- `balance_full_vehicle_description/` 包含 17 连杆整车（平衡底盘、双轴云台、弹舱供弹总成、六寸充气轮胎，已移除 NUC 及支架）ROS 2 URDF、MuJoCo 闭链气弹簧五地形仿真、RTX 4090 多进程并发 PPO 加特权历史编码器训练套件、Jupyter 双视图实时可视化组件与最新收敛权重
- `balance_chassis_description/` 包含 15 连杆纯底盘 ROS 2 URDF、RViz 闭链关节滑块预览节点以及底盘站立与多地形基线训练工程

## 整车物理与执行器参数

| 模块 | 参数规格 |
| --- | --- |
| 整车总质量 | `15.971 kg`（纯底盘 `11.245 kg`，已剔除原 NUC 与安装板） |
| 髋关节电机 | 4 台小米铁蛋一代电机（单台 `0.560 kg`，额定 `24 V`，峰值 `32.0 N·m`，仿真限幅 `26.0 N·m`，最高转速 `220 rpm`，外置 `20T` 链传动比 `1`） |
| 驱动轮总成 | 2 台大疆 `M3508` 配 `15.8` 传动比港科 26 开源减速箱（轮端仿真限幅 `4.2 N·m`，空载约 `61.35 rad/s`）与半径 `0.075 m` 六寸充气轮胎 |
| 悬架气弹簧 | 2 根 `15-6-250` 空间气弹簧肌腱，标称推力 `250 N` |
| 云台双轴 | `gimbal_yaw` 连续旋转轴与承载发射机构、摩擦轮、相机及 IMU 的 `gimbal_pitch` 俯仰轴 |
| 推理与控制周期 | 物理积分 `500 Hz`，策略推理 `50 Hz`（`control_dt = 0.02 s`），输入 `145` 维（`29` 维本体与云台观测叠 `5` 帧），输出 `6` 维（四髋加两轮） |

## 五地形盲测指标（`v2_slope_step` 最优权重）

`balance_full_vehicle_description/training_results_full_vehicle/` 收录了 `full_vehicle_main_s17` 第 `31,588,352` 步胜出检查点在 `Lv.4` 零课程 150 回合五地形盲测中的评估结果，平均存活时长 `9.9345 s`（满分 `10.00 s`），平均回合回报 `539.19`，平均速度误差 `0.1508 m/s`，平均高度误差 `0.0290 m`。

| 地形分区 | 回合数 | 通关率 |
| --- | --- | --- |
| `flat` 平地 | 27 | `100.0%` |
| `slopes` 双向陡坡与侧倾桥 | 31 | `100.0%` |
| `steps` 台阶、金字塔阶梯与搓板路 | 24 | `100.0%` |
| `rough` 连续起伏高度场 | 36 | `100.0%` |
| `mixed` 高地堡垒与坡阶复合天桥 | 32 | `96.88%` |
| 五场景综合 | 150 | `99.33%` |

## 部署模型与大文件说明

- `balance_full_vehicle_description/training_results_full_vehicle/actor_best.onnx` 为 RDK X5 部署用 float32 ONNX 策略模型（与 PyTorch 最大绝对误差 `4.47e-7`）
- `balance_full_vehicle_description/training_results_full_vehicle/actor_best.jit.pt` 为 TorchScript 策略模型（与 PyTorch 最大绝对误差 `0.0`）
- `balance_full_vehicle_description/training_results_full_vehicle/best.pt` 与 `checkpoint.pt` 分别用于最优推理复现与断点续训
- 3 个超过 `50 MB` 的原始高精度 RViz CAD 网格通过 Git LFS 托管，MuJoCo 物理仿真使用的 `meshes_visual/*.stl` 与全部 `.onnx`、`.pt` 权重均直接存入常规 Git 对象，无 LFS 环境克隆后可直接运行仿真与推理

## 快速运行

```bash
cd balance_full_vehicle_description
python simulation/scene_generator_full.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u training/train_full_vehicle.py --model simulation/balance_full_multiscene.xml --out runs/full_vehicle_v2 --device cuda --num-envs 1536 --threads 10 --steps 32000000 --gas-spring-force 250.0 --arch history_encoder
```

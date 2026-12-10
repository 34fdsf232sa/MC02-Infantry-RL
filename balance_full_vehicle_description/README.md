# 平衡步兵全车模型与多场景强化学习套件（`v4-6dof`）

本目录包含完整平衡步兵整车的 ROS 2 URDF 描述文件、MuJoCo 闭链 **20 颗被动滚动导轮（`6-DOF` 导轮轴）与 `0 N` 无气弹簧** 物理模型，以及五地形全车强化学习训练与平静版 `v3` 实时监控面板。整车合并了平衡底盘、弹舱与底部拨弹盘供弹总成、六寸充气轮胎以及双自由度步兵云台，并移除了原有 NUC 主机与全部 NUC 安装支架。

## 运动学拓扑与驱动配置

- `urdf/balance_full_vehicle.urdf` 包含 17 个主体连杆与 20 个独立 `continuous` 被动导轮旋转副。
- `simulation/balance_full.xml` 与 `simulation/balance_full_multiscene.xml` 在树形结构基础上提供 4 个五连杆销轴闭合约束、**6 根同轴导轮轴（`gw_axle_a1..a6`，共承载 4 颗 `Ø40×10` 飞坡导轮 + 16 颗 `Ø30×10` 腹/前/后下导轮）**、内缩防挂坎底盘碰撞箱以及 `-0.232 kg` 质量补偿（总质量保持 `15.971 kg`），默认设置 `--gas-spring-force 0.0`（零气弹簧）。
- 4 路髋关节执行器采用小米铁蛋一代电机参数，单电机质量 `0.560 kg`，额定 `24 V`，峰值扭矩 `32.0 N·m`，仿真限幅 `26.0 N·m`，最高输出转速 `220 rpm`，外置 `20T` 链传动比为 `1`。
- 2 路驱动轮采用大疆 `M3508` 电机配 `15.8` 传动比港科 26 开源减速箱及半径 `0.075 m` 的六寸充气轮胎总成。
- 2 路云台关节包含 `GM6020` 驱动的 `gimbal_yaw` 连续旋转轴与承载枪管、双 `3508` 摩擦轮、海康工业相机及 `DM-IMU` 的 `gimbal_pitch` 俯仰轴。

## 全车多场景强化学习训练与实时可视化

- `simulation/scene_generator_full.py` 生成平地、连续双向坡道、越障台阶与三级楼梯、平滑随机起伏地面以及混合地形五个静态分区。
- `training/full_vehicle_env.py` 在 `500 Hz` 物理步长下同步驱动云台三维世界坐标随机索敌摆动与 3 秒防卡坎停滞判停，并将云台状态并入 `5` 帧历史盲走观测（共 `145` 维输入）与 `156` 维非对称特权价值网络，保持 `--resume` 观测/动作维度完全兼容。
- `training/train_full_vehicle.py` 支持五阶段自动课程晋级、HIMLoco 世界模型辅助损失、对称增强、分地形独立评估以及 TorchScript / ONNX 导出。
- `live_gui_assets/` 提供精简加载器 `live_rl_dashboard.ipynb`、原生 MuJoCo 优先的平静版 `v3` 全屏面板 `dashboard_embed.js` 与实时桥接脚本 `live_arena.py` / `native_mujoco_gui.py`。

```bash
python simulation/scene_generator_full.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u training/train_full_vehicle.py --model simulation/balance_full_multiscene.xml --out runs/v4_20guide_wheels_6dof --resume training_results_full_vehicle/best.pt --device cuda --num-envs 1024 --threads 12 --steps 38000000 --gas-spring-force 0.0 --arch history_encoder --symmetry-aug --aux-world-model
```

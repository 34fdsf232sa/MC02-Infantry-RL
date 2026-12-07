# 平衡步兵全车模型与多场景强化学习套件

本目录包含完整平衡步兵整车的 ROS 2 URDF 描述文件、MuJoCo 闭链气弹簧物理模型以及五地形全车强化学习训练模块。整车合并了平衡底盘、弹舱与底部拨弹盘供弹总成、六寸充气轮胎以及双自由度步兵云台，并按硬件改动移除了原有 NUC 主机与全部 NUC 安装支架。

## 运动学拓扑与驱动配置

- `urdf/balance_full_vehicle.urdf` 包含 17 个刚体连杆与 16 个树形关节，采用髋轴中点前左上坐标系。
- `simulation/balance_full.xml` 与 `simulation/balance_full_multiscene.xml` 在树形结构基础上提供 4 个五连杆销轴闭合约束与 2 根 `15-6-250 250N` 空间气弹簧肌腱。
- 4 路髋关节执行器采用小米铁蛋一代电机参数，单电机质量 `0.560 kg`，额定 `24 V`，峰值扭矩 `32.0 N·m`，最高输出转速 `220 rpm`，外置 `20T` 链传动比为 `1`。
- 2 路驱动轮采用大疆 `M3508` 电机配 `15.8` 传动比港科 26 开源减速箱及半径 `0.075 m` 的六寸充气轮胎总成。
- 2 路云台关节包含 `GM6020` 驱动的 `gimbal_yaw` 连续旋转轴与承载枪管、双 `3508` 摩擦轮、海康工业相机及 `DM-IMU` 的 `gimbal_pitch` 俯仰轴。

## 全车多场景强化学习训练

- `simulation/scene_generator_full.py` 生成平地、连续双向坡道、越障台阶与三级楼梯、平滑随机起伏地面以及混合地形五个静态分区。
- `training/full_vehicle_env.py` 在 `500 Hz` 物理步长下同步驱动云台三维世界坐标随机索敌摆动，并将云台相对编码器状态并入 `5` 帧历史盲走观测（共 `145` 维输入）与 `156` 维非对称特权价值网络。
- `training/train_full_vehicle.py` 支持五阶段自动课程晋级、分地形独立评估以及 TorchScript 与 ONNX 权重导出。

```bash
python simulation/scene_generator_full.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u training/train_full_vehicle.py --model simulation/balance_full_multiscene.xml --out runs/full_vehicle_v1 --device cuda --num-envs 128 --threads 10 --steps 20480000 --gas-spring-force 250.0 --arch history_encoder
```

# 平衡步兵多场景强化学习训练方案

本目录新增的 `multiscene_env.py`、`train_multiscene.py` 与 `simulation/scene_generator.py` 为完全独立的多场景训练模块，不改动首轮单场景文件（`simulation/balance.xml`、`training/balance_env.py`、`training/train_balance.py`）。

## 1. 社区方案提炼与本车映射

- **复旦星云 EGA 战队（1940342）**：采用 25 维盲走观测（角速度 3 + 重力投影 3 + 指令 3 + 4 髋关节角 4 + 6 关节速度 6 + 上一拍动作 6），配合 5 帧历史观测编码器（`5×25 -> latent -> Actor`）与并联闭链直接力矩映射，最终导出 ONNX 部署；并指出闭链在剧烈冲击下可能翻分支或需要高频/限幅保护。
- **华南虎战队（1942489）**：强调在 RL 中保留并联闭链与气弹簧，并将仿真频率提高到 **500 Hz**（`dt=0.002`）以抑制剧烈运动时的闭链脱链残差；采用**稠密奖励塑形**（参考轨迹/连续核函数，避免辅助外力退火导致策略梯度反转）；强调 **20 ms 级观测/动作延迟随机化**与 **real2sim 离线参数辨识**（录制真机轨迹在 MuJoCo 回放对齐阻尼与电枢惯量），以及保留 0 速指令样本防止定点漂移。

本车硬件与本方案的对应关系如下：

| 模块 | 本车实测/设计参数 | 多场景仿真配置 |
| --- | --- | --- |
| 闭环腿部机构 | 15 刚体 + 4 个 `connect` 销轴闭链，CAD 差角安全区 `[-1.20, +1.10] rad` | 保留原闭链，`500 Hz` 物理步长 (`timestep=0.002`)，每子步检查差角保护带 |
| 髋关节电机 | 4× 小米铁蛋一代（24V，峰值 32 N·m，最高 220 rpm = 23.04 rad/s，内置 9:1，外链 20T:20T） | 默认训练限幅 `16 N·m / 14 rad/s`（可调至 `24~32 N·m`），目标摆幅 `±0.42 rad` |
| 轮电机 | 2× DJI M3508 + 15.8:1 减速箱，6 寸充气胎（`R=0.075 m`），轮距 `400.78 mm` | 轮端限矩 `2.2 N·m`（受转子上限 `0.17 N·m × 15.8 × 0.82` 约束），空载 `61 rad/s` 衰减 |
| 气弹簧 | 左右各 1 根 `15-6-250 250N`（展开中心距 `250 mm`，行程 `80~85 mm`） | `balance_multiscene.xml` 内置空间肌腱 `left/right_gas_spring`（站姿长 `0.248 m`），可通过 `--gas-spring-force 250` 一键开启或 `0` 关闭 |

## 2. 五区静态竞技场与课程设计

`simulation/scene_generator.py` 在单一静态 `MjModel` 中构建了 5 个互不干扰的地形区域（完全兼容 `mujoco.rollout.Rollout` 多线程并行）：

1. **Zone 0 平地 (`flat`, `(0, 0)`)**：高速前后移动（`±1.2 m/s`）、转向/小陀螺（`±2.2 rad/s`）、变腿高（`±0.06 m`）及 20% 零速定点保持。
2. **Zone 1 斜坡 (`slopes`, `(15, 0)`)**：双向 `6° / 10° / 14° / 18°` 坡道与平台过渡。
3. **Zone 2 台阶/坎 (`steps`, `(-15, 0)`)**：`4 / 7 / 10 / 13 cm` 单坎及 `4/8/12 cm` 三级楼梯。
4. **Zone 3 崎岖颠簸路面 (`rough`, `(0, 15)`)**：`128×128` 多频平滑高度场（最高 `6.5 cm`）。
5. **Zone 4 混合地形 (`mixed`, `(0, -15)`)**：斜坡 + 坎的连续组合场景。

课程推进逻辑（`--curriculum 1`）：`Level 0`（平地低速站立与慢速跟踪）→ `Level 1`（平地全速 + 转向 + 变腿高）→ `Level 2`（加入斜坡）→ `Level 3`（加入台阶/坎）→ `Level 4`（全地形 + 崎岖 + 混合 + 强推扰）。当最近 512 回合完整存活率达到 `--curriculum-advance-frac`（默认 `0.78`）时自动升级。

## 3. 观测、非对称 Critic 与 Sim2Real 域随机化

- **Actor 盲走观测**：`5 × 25 = 125` 维（每帧仅含 IMU 角速度、重力投影、3D 指令、4 髋位置/速度、2 轮速、上一拍动作，可无依赖迁移实机）。
- **Asymmetric Critic 特权观测**：`134` 维（在 Actor 观测基础上增加真实体坐标系线速度、相对地形高度误差与地形 zone one-hot）。
- **Sim2Real 扰动与延迟**：默认开启 `0~20 ms`（`0~1` 控制步）观测与动作随机延迟、电机力矩 `±12%`、PD 增益 `±12%`、等效负载质量 `±1.2 kg`、周期性水平推扰 `0.06 N·s/kg`。

## 4. 云端启动与验证命令

```bash
# 1. 如需开启 250N 气弹簧，先生成对应场景（默认 0N 关闭）
python simulation/scene_generator.py --gas-spring-force 250

# 2. 云端 GPU/多核启动多场景课程训练（推荐 128 环境 + 16 线程）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u training/train_multiscene.py \
  --model simulation/balance_multiscene.xml \
  --out runs/multiscene_v1 \
  --device cuda \
  --num-envs 128 \
  --threads 16 \
  --steps 4096000 \
  --gas-spring-force 250 \
  --arch history_encoder

# 3. 断点续训
python -u training/train_multiscene.py \
  --model simulation/balance_multiscene.xml \
  --out runs/multiscene_v1 \
  --resume runs/multiscene_v1/checkpoint.pt \
  --device cuda \
  --steps 8192000

# 4. 分场景独立评估并导出 ONNX 部署模型
python -u training/train_multiscene.py \
  --model simulation/balance_multiscene.xml \
  --out runs/multiscene_eval \
  --resume runs/multiscene_v1/best.pt \
  --eval-only \
  --eval-episodes 64 \
  --export-onnx runs/multiscene_v1/actor.onnx
```

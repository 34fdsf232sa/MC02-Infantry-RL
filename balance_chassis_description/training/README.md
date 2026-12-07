# 轮腿底盘站立平衡训练

`train_balance.py` 训练策略在固定平面上原地站立，并在单次水平方向推扰下恢复。每个环境使用 MuJoCo 多刚体接触动力学。原生 MuJoCo 在 CPU 线程池推进各环境，PyTorch 在所选 CPU 或 CUDA GPU 上执行策略推理和 PPO 更新。

## 运行

在有 PyTorch 2.6 或以上版本的 Python 3.11 环境中执行。`--model` 指向随包交付的 MJCF 场景，需保留场景引用的资源相对路径。

```bash
python -m pip install 'mujoco>=3.3.2,<4.1' 'numpy>=1.24'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u train_balance.py --model /path/to/balance_scene.xml --out runs/balance_01 --device cuda --num-envs 64 --threads 10 --steps 512000 --seed 17
```

仅有 CPU 时选 `--device cpu`。每次 PPO 更新后原子替换 `checkpoint.pt`，评估成绩改善时写入 `best.pt`。`metrics.jsonl` 每行记录一个完整更新。`run.json` 记录实际物理步长、执行器顺序、场景指纹及训练参数。`--steps` 是本次运行结束时的累计交互步数。

```bash
python -u train_balance.py --model /path/to/balance_scene.xml --out runs/balance_01 --resume runs/balance_01/checkpoint.pt --device cuda --steps 1024000
python -u train_balance.py --model /path/to/balance_scene.xml --out runs/eval --resume runs/balance_01/best.pt --eval-only --eval-episodes 64 --device cuda
```

更改过的物理参数需在续训和独立评估时使用同一组参数。策略与优化器从检查点恢复，各环境从新的站立初态开始。评估使用固定、独立于采样的随机种子和确定性策略，报告平均与最短站立秒数、保持到时限的比例，以及经历推扰的回合数。逐电机日志提供请求的输出扭矩 RMS 与触及静态软件上限的样本占比。默认时限 5 秒，默认水平方向冲量为每千克 0.045 N·s。

## 执行器和建模参数

模型使用 Z 向上，`base_link` 有唯一自由基座；`stand` 关键帧给出完整站姿。在模型提供 `stand.ctrl` 时，程序采用这六项作为训练策略的静态重力补偿基准，记录于 `run.json` 的 `stand_feedforward_Nm`。程序按实际限矩截断基准与策略增量的合力，并拒绝超过本次仿真软件上限的基准；缺省基准为零。四个髋部执行器的名字依次是 `left_front_hip`、`left_rear_hip`、`right_front_hip`、`right_rear_hip`，分别施力于每侧同轴曲柄和大腿输入。`left_wheel`、`right_wheel` 驱动左右轮。程序通过 `actuator_trnid` 找到真实关节，闭环约束与被动杆件由物理模型处理。

- 四台小米铁蛋关节电机每台质量 0.560 kg。用户提供的规格为供电 12–30 V、额定电压 24 V、最大电流 40 A、最大输出扭矩 32 N·m、最高输出转速 220 rpm（23.03835 rad/s）、21 对极、内置 9∶1 减速。持续额定扭矩和峰值允许时长未知。首次训练使用 8 N·m 和 8 rad/s 的可调仿真软件限幅；最大规格与软件限幅具有不同含义。阻抗增益默认 36 N·m/rad 和 1 N·m·s/rad，策略目标范围 ±0.28 rad。外链按从动齿数/主动齿数定义，左右前后均为 CAD 实测 20∶20。模型使用电机成品输出侧参数，内置 9∶1 的机械增益已经体现在给定转速和扭矩中。
- 两个 DJI M3508 的外置减速比为用户指定的 15.8。轮端软件限矩默认 2 N·m/轮，同时使用转子侧 0.16 N·m 与效率 0.82 折算上限，并取较小者。所需轮端扭矩除以场景内的 `gear × gain` 后送入执行器，传动比只折算一次。仅在同方向驱动超过空载速度的 85% 时线性收小扭矩，默认空载速度 61 rad/s；反向制动保留限矩。模型内更严格的力矩/控制范围继续生效。
- 以上限矩、转速衰减、效率、增益和扰动均为可调整的仿真假设。四个电机的物理正反方向、实际有效转矩及装配传动损耗还需实测。`python train_balance.py --help` 可查看全部参数。

角速度、速度、髋关节角、轮速及上一步动作构成策略的主要输入。重力方向以底盘坐标表示，位置使用自由基座相对初始原点的位移。前后髋两路目标的差角（前减后）投影到 [−1.20, 1.10] rad。物理轨迹每个子步会检查差角，进入 0.04 rad 保护带会降低奖励，触及 −1.24 或 +1.14 rad 即结束回合。该保护带位于左右大腿对上连杆的实测接触边界 [−1.354,+1.183] rad 内。每个控制周期按场景的 `timestep` 积分。默认失衡条件为倾角超过约 38°、底盘高度越界或水平漂移超过 1 m。独立评估的站立成绩可以用来比较不同检查点。

# Open-Source Wheel-Legged & Legged RL Benchmarks vs. MC02-Infantry-RL (v2 & v3 Springless)

> **Purpose:** Concrete, source-verified benchmark audit comparing public open-source wheel-legged / bipedal-wheeled / legged RL repositories against MC02-Infantry-RL (`repo/balance_full_vehicle_description/training/full_vehicle_env.py`, `train_full_vehicle.py`, `v3_research_and_design.md`, and `v3_springless/`).  
> **Verification Method:** Every number and formula below was extracted directly from raw GitHub source files fetched via read-only HTTP (`200 OK`) and cross-checked against live MC02 v2 telemetry (`#31`, `#34`).

---

## 1. Verified Open-Source Repository Index

| Short ID | Repository & Exact Inspected Source Files | Stars | Morphology & Sim | Control / Sim Freq |
|---|---|---:|---|---|
| **RSL-RL** | [`leggedrobotics/rsl_rl`](https://github.com/leggedrobotics/rsl_rl): [`rsl_rl/algorithms/ppo.py`](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/ppo.py), [`rsl_rl/extensions/symmetry.py`](https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/extensions/symmetry.py) | 3,191 | Core RL library (PPO, KL-adaptive LR, Symmetry) | Agnostic |
| **LeggedGym** | [`leggedrobotics/legged_gym`](https://github.com/leggedrobotics/legged_gym): [`legged_robot_config.py`](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py), [`legged_robot.py`](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py) | 3,216 | Quadruped / Biped (Isaac Gym) | 50 Hz / 200 Hz (`decim=4`) |
| **HIMLoco** | [`Sage-PhysicalAI/HIMLoco`](https://github.com/Sage-PhysicalAI/HIMLoco) *(redirect from `OpenRobotLab/HIMLoco`)*: [`him_ppo.py`](https://github.com/Sage-PhysicalAI/HIMLoco/blob/main/rsl_rl/rsl_rl/algorithms/him_ppo.py), [`him_estimator.py`](https://github.com/Sage-PhysicalAI/HIMLoco/blob/main/rsl_rl/rsl_rl/modules/him_estimator.py), [`legged_robot_config.py`](https://github.com/Sage-PhysicalAI/HIMLoco/blob/main/legged_gym/legged_gym/envs/base/legged_robot_config.py), [`go1_config.py`](https://github.com/Sage-PhysicalAI/HIMLoco/blob/main/legged_gym/legged_gym/envs/go1/go1_config.py) | 1,005 | Blind rough-terrain legged RL (Isaac Gym) | 50 Hz / 200 Hz (`decim=4`) |
| **Tron1-WF** | [`limxdynamics/tron1-rl-isaacgym`](https://github.com/limxdynamics/tron1-rl-isaacgym) *(also canonical target of `pointfoot-legged-gym`)*: [`wheelfoot_flat_config.py`](https://github.com/limxdynamics/tron1-rl-isaacgym/blob/master/legged_gym/envs/wheelfoot_flat/wheelfoot_flat_config.py), [`wheelfoot_flat.py`](https://github.com/limxdynamics/tron1-rl-isaacgym/blob/master/legged_gym/envs/wheelfoot_flat/wheelfoot_flat.py), [`ppo.py`](https://github.com/limxdynamics/tron1-rl-isaacgym/blob/master/legged_gym/algorithm/ppo.py) | 130 | **Bipedal wheel-legged** (`WF_TRON1A`, 22.3 kg, 6 leg + 2 wheel, **springless**) | 50 Hz / 200 Hz (`decim=4`) |
| **WLG** | [`clearlab-sustech/Wheel-Legged-Gym`](https://github.com/clearlab-sustech/Wheel-Legged-Gym): [`legged_robot_config.py`](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/envs/base/legged_robot_config.py), [`wheel_legged_config.py`](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/envs/wheel_legged/wheel_legged_config.py), [`wheel_legged_vmc_config.py`](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/envs/wheel_legged_vmc/wheel_legged_vmc_config.py), [`wheel_legged_vmc.py`](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/envs/wheel_legged_vmc/wheel_legged_vmc.py), [`legged_robot.py`](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/envs/base/legged_robot.py), [`ppo.py`](https://github.com/clearlab-sustech/Wheel-Legged-Gym/blob/master/wheel_legged_gym/rsl_rl/algorithms/ppo.py) | 720 | **Bipedal 2-DOF/leg wheel-legged** (Joint PD & VMC, **springless**, 6-act) | 100 Hz / 200 Hz (`decim=2`) |
| **Diablo** | [`L-SY/wheeled_bipedal_gym`](https://github.com/L-SY/wheeled_bipedal_gym): [`diablo_config.py`](https://github.com/L-SY/wheeled_bipedal_gym/blob/main/wheeled_bipedal_gym/envs/diablo/diablo_config.py), [`diablo_vmc_config.py`](https://github.com/L-SY/wheeled_bipedal_gym/blob/main/wheeled_bipedal_gym/envs/diablo_vmc/diablo_vmc_config.py) | 18 | **Direct-drive bipedal wheel-legged** (Diablo, 6-act, **springless**) | 40 Hz / 200 Hz (`decim=5`) |
| **5Bar-WL** | [`Gary-KU/wheelleg-rl`](https://github.com/Gary-KU/wheelleg-rl) *(redirect from `wheelleg-isaacgym`)*: [`config_base.py`](https://github.com/Gary-KU/wheelleg-rl/blob/main/src/wheelleg/backends/isaacgym/config_base.py), [`rewards_flat.py`](https://github.com/Gary-KU/wheelleg-rl/blob/main/src/wheelleg/backends/isaacgym/rewards_flat.py), [`leg_control.py`](https://github.com/Gary-KU/wheelleg-rl/blob/main/src/wheelleg/core/control/leg_control.py), [`constants.py`](https://github.com/Gary-KU/wheelleg-rl/blob/main/src/wheelleg/core/constants.py) | — | **5-bar closed-chain wheel-legged** (4 hips + 2 wheels, IsaacGym + MuJoCo, **springless**) | 50 Hz / 2000 Hz (`decim=40`) |
| **MuJoCo-PG** | [`google-deepmind/mujoco_playground`](https://github.com/google-deepmind/mujoco_playground): [`locomotion_params.py`](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/config/locomotion_params.py), [`go1/joystick.py`](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/joystick.py), [`go1/randomize.py`](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/go1/randomize.py), [`berkeley_humanoid/joystick.py`](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/berkeley_humanoid/joystick.py), [`g1/joystick.py`](https://github.com/google-deepmind/mujoco_playground/blob/main/rss2025/mujoco_playground/_src/locomotion/g1/joystick.py) | 2,377 | MuJoCo-native locomotion (Go1, Berkeley Humanoid, G1) | 50 Hz / 250–500 Hz |
| **IsaacLab** | [`isaac-sim/IsaacLab`](https://github.com/isaac-sim/IsaacLab): [`velocity_env_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/velocity_env_cfg.py), [`curriculums.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/mdp/curriculums.py), [`anymal_c/rsl_rl_ppo_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/anymal_c/agents/rsl_rl_ppo_cfg.py), [`g1/rough_env_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/v2.1.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/g1/rough_env_cfg.py), [`symmetry_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_rl/isaaclab_rl/rsl_rl/symmetry_cfg.py) | 8,825 | Reference ManagerBasedRLEnv + RSL-RL symmetry | 50 Hz / 200 Hz (`decim=4`) |

---

## 2. PPO, Symmetry & History-Encoder Hyperparameter Comparison

| Parameter | MC02 v2 Baseline | MC02 v3 Springless | RSL-RL (`main`) | Tron1-WF | WLG (`Wheel-Legged-Gym`) | HIMLoco | 5Bar-WL (`Gary-KU`) | MuJoCo-PG (RSL-RL / Brax) | IsaacLab (`AnymalC`) |
|---|---|---|---|---|---|---|---|---|---|
| **Policy MLP** | `45→256→128→64→6` (ELU) | `61→512→256→128→6` (ELU) | `[512, 256, 128]` (ELU) | `[512, 256, 128]` (ELU) | `[128, 64, 32]` (ELU) | `[512, 256, 128]` (ELU) | `[512, 256, 128, 64]` (ELU) | `[512, 256, 128]` | `[512, 256, 128]` (ELU) |
| **Critic MLP** | `156→256→128→64→1` | `156→512→256→128→1` | `[512, 256, 128]` | `[512, 256, 128]` | `[256, 128, 64]` | `[512, 256, 128]` | `[256, 128, 64]` | `[512, 256, 128]` | `[512, 256, 128]` |
| **History Encoder** | `145→128→64→16` (`H=5`) | `145→256→128→32` (`H=5`) + 2048-wide WM | Optional | `280→256→128→3` (`H=10`, **detached**) | `135→128→64→3` (`H=5`, **separate opt**) | `270→128→64→(3+16)` (`H=6`, L2-norm + SwAV, **detached**) | Stacked 6 frames (`198D`) directly | `H=1` (privileged critic) | Stacked / asymmetric critic |
| **Init Policy Std** | `0.40` (uniform, tanh-squashed) | `0.40` (uniform, tanh-squashed) | `1.0` (unsquashed) | `1.0` (unsquashed) | `0.50` (unsquashed) | `1.0` (unsquashed) | **`[0.03]*4 + [0.25, 0.25]`** (asymmetric!) | `1.0` | `1.0` |
| **LR & Schedule** | `3e-4` fixed | `3e-4` KL-adaptive `[1e-5, 1e-3]` (per epoch) | `1e-3` KL-adaptive `[1e-5, 1e-2]` (per MB) | `1e-3` KL-adaptive `[1e-5, 1e-2]` | `1e-3` KL-adaptive + **`kl_decay`** | `1e-3` KL-adaptive | `1e-3` KL-adaptive `[1e-5, 1e-2]` | `3e-4` fixed (RSL-RL & Brax) | `1e-3` KL-adaptive |
| **`desired_kl`** | Early-stop `0.035` | `0.01` (+ stop `0.035`) | `0.01` (analytic KL) | `0.01` (analytic KL) | **`0.005 → 0.002`** (VMC linear decay) | `0.01` (analytic KL) | `0.008` | `0.01` | `0.01` |
| **KL Estimator** | MC `k3` (`(r-1)-logr`) | MC `k3` isolated to `[:b]` | Analytic Gaussian on `[:orig]` | Analytic Gaussian | Analytic Gaussian | Analytic Gaussian | Analytic Gaussian | Analytic Gaussian | Analytic Gaussian |
| **`clip_param` / Value Clip** | `0.2` / **No** | `0.2` / **Yes** (`0.2`) | `0.2` / **Yes** (`0.2`) | `0.2` / **Yes** (`0.2`) | `0.2` / **Yes** (`0.2`) | `0.2` / **Yes** (`0.2`) | `0.2` / **Yes** (`0.2`) | `0.2` / **Yes** | `0.2` / **Yes** (`0.2`) |
| **`value_loss_coef`** | `0.5` | `0.5` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` | `1.0` |
| **`entropy_coef`** | `0.003` | `0.003` | `0.01` | `0.01` | `0.01` | `0.01` | `0.005` | `0.001` (RSL-RL) / `0.005–0.01` (Brax) | `0.005` |
| **`gamma` / `lam`** | `0.99 / 0.95` | `0.99 / 0.95` | `0.99 / 0.95` | `0.99 / 0.95` | `0.99 / 0.95` | `0.99 / 0.95` | `0.995 / 0.95` | `0.99/0.95` (RSL) / `0.97` (Brax) | `0.99 / 0.95` |
| **Horizon (`num_steps`)** | `64` (`1.28 s`) | `64` (`1.28 s`) | `24` (`0.48 s`) | `24` (`0.48 s`) | `48` (`0.48 s` @100Hz) | `100` (`2.0 s`) | `25` (`0.50 s`) | `24` (RSL) / `20` (Brax) | `24` (`0.48 s`) |
| **Epochs / Minibatches** | `5` / `8` (`mb=1024`) | `6–8` / `16` (`half_mb=2048`, `2×` sym=`4096`) | `5` / `4` | `5` / `4` | `5` / `4` | `5` / `4` | `5` / `5` | `5/4` (RSL) / `4/32` (Brax) | `5` / `4` |
| **`max_grad_norm`** | `1.0` | `1.0` (`0.5` enc aux) | `1.0` | `1.0` | `1.0` (`0.1` enc, Diablo `0.1`) | `1.0` (`10.0` est) | `1.0` | `1.0` | `1.0` |
| **Obs Normalization** | None | GPU `RunningMeanStd` (symmetrized) | Empirical norm (`obs`) | Hand-scaled | Hand-scaled | Hand-scaled | Hand-scaled | `empirical_normalization=True` | `empirical_normalization` opt |
| **Symmetry Aug** | None | Data aug `2×` + mirror loss (`0.25` mean + `0.05` std) | Data aug `2×` + mirror loss (`0.1–1.0`, target detached) | None | None | None | None | None | `RslRlSymmetryCfg` (`use_data_augmentation` + `use_mirror_loss`) |

### Key PPO & Encoder Insights for MC02 v3
1. **Symmetry KL Isolation Verified Against `rsl_rl`:** `leggedrobotics/rsl_rl/algorithms/ppo.py` (L244–252) explicitly slices `distribution_params = tuple(p[:original_batch_size] ...)` and `entropy[:original_batch_size]` when symmetry augmentation is active. MC02 v3 (`#30`) matches this exact pattern (`kl_val` on `[:b]`).
2. **Encoder Gradient Contention Warning (All 3 Reference Repos Detach Encoder from PPO!):**
   - In **HIMLoco** (`him_estimator.py` L60–68: `return vel.detach(), z.detach()`), **Tron1-WF** (`wheelfoot_flat_config.py` L342: `output_detach = True`), and **Wheel-Legged-Gym** (`wlg_ppo.py` L48–62: `self.optimizer` excludes `encoder`, trained solely by `extra_optimizer` with `grad_clip = 0.1`), the history encoder is **never updated simultaneously by two competing Adam optimizers**.
   - In MC02 v3, `net.encoder` is updated by **both** PPO `opt` (via actor surrogate + `0.08 * aux_p`) AND `enc_aux_opt` (`lr=5e-5`, `aux_updates=32..48` on off-policy GPU replay). While low `enc_aux_opt` LR (`5e-5`) and tight grad clip (`0.5`) dampen interference, **watch live telemetry**: if `approx_kl` oscillates wildly or `aux_wm_loss` rebounds after replay fills, either (a) add `F.normalize(z, p=2, dim=-1)` or `LayerNorm(32)` to `net.encoder` output (like official HIMLoco) so PPO and WM share a bounded latent hypersphere, or (b) cap `enc_aux_opt` steps to `8–16` per rollout (while keeping `wm_opt` at `32–48` to maintain T4 compute saturation!).
3. **Late-Stage `kl_decay` (`Wheel-Legged-Gym` `wheel_legged_vmc_config.py` L74–76):** WLG starts with `desired_kl = 0.005` and linearly decays it to `0.002` over training. For MC02 v3, keeping `desired_kl = 0.01` through Lv.0–2 and stepping it down to `0.005–0.006` once Lv.3–4 is reached eliminates late-stage return wobble.
4. **Entropy Floor (`entropy_coef = 0.003` vs `0.005–0.01`):** MC02 uses `0.003` with `tanh`-squashed actions (`log_std ∈ [-2.5, 0.5]`). If `@neon-telemetry` flags entropy dropping below `0.4` before Lv.2 (premature convergence on flat), bump `entropy_coef` to `0.005–0.008` (matching `IsaacLab` `0.005` / `5Bar-WL` `0.005` / `RSL-RL` `0.01`).

---

## 3. PD Gains, Action Scales & Wheel-Hip Actuation Architecture

| System | Robot Mass | Hip/Leg Control Mode | Leg `Kp` [N·m/rad] | Leg `Kd` [N·m·s/rad] | Leg Action Scale | **1σ Init Hip Torque Shock** (`Kp·scale·std`) | Wheel Control Mode | Wheel `Kd` / Scale | Gravity Feedforward |
|---|---:|---|---:|---:|---:|---:|---|---|---|
| **MC02 v2** *(250N springs)* | 15.97 kg | Joint PD + `key_ctrl` FF | `52.0` | `1.6` | `0.45 rad` (`tanh`) | `8.9 N·m` (`std=0.40`) | Direct torque (`±4.2 N·m` + back-EMF cap) | `scale = 4.2 N·m` | 250N gas springs + stale `key_ctrl` |
| **MC02 v3** *(0N springless)* | 15.97 kg | Joint PD + pinned-PI FF (`#35`) | **`80.0`** | **`2.6`** | `0.45 rad` (`tanh`) | **`13.7 N·m`!** *(+10.42 N·m rear-hip FF = **24.1 N·m** @ 1σ, cap 26 N·m!)* | Direct torque (`±4.2 N·m` + back-EMF cap) | `scale = 4.2 N·m` | Static `[+1.97, -10.42, +1.97, -10.42] N·m` (`#35`) |
| **Tron1-WF** | 22.3 kg | Joint PD | `42.0` | `2.5` | `0.25 rad` | `10.5 N·m` (`cap=80 N·m`, 13% cap) | **Velocity PD** (`Kp=0`) | `Kd=0.8`, `vel_scale=0.5` | None (learned, 80 N·m motors) |
| **WLG (Joint PD)** | ~8–10 kg | Joint PD | `40.0` | `1.0` | `0.50 rad` | `10.0 N·m` (`std=0.5`) | **Velocity PD** (`Kp=0`) | `Kd=0.5`, `vel_scale=10.0` | None |
| **WLG (VMC)** | ~8–10 kg | **Polar VMC** `(θ₀, L₀)` | `kp_θ=50`, `kp_L=900 N/m` | `kd_θ=3.0`, `kd_L=20 N·s/m` | `θ: 0.5`, `L: 0.1 m` | Decoupled radial/pitch | **Velocity PD** (`Kp=0`) | `Kd=0.5`, `vel_scale=10.0` | **`F_ff = 40.0 N`** via `J^T F` |
| **Diablo (Joint)** | ~14–16 kg | Joint PD + FF | `15.0` (hip), `18.0` (knee) | `0.3` / `0.2` | `0.50 rad` | `~4.5 N·m` | **Velocity PD** (`Kp=0`) | `Kd=0.3`, `vel_scale=10.0` | **`F_ff = 60.0 N`** |
| **Diablo (VMC)** | ~14–16 kg | **Polar VMC** `(θ₀, L₀)` | `kp_θ=10`, `kp_L=300 N/m` | `kd_θ=1.0`, `kd_L=8.0 N·s/m` | `θ: 0.5`, `L: 0.1 m` | Soft & compliant | **Velocity PD** (`Kp=0`) | `Kd=0.8`, `vel_scale=10.0` | **`F_ff = 60.0 N`** via `J^T F` |
| **5Bar-WL (`Gary-KU`)** | 5-bar WL | **4-Hip PD + Radial J^T FF** | **`80.0`** | `0.2` (+ optional `diff_kd`) | **`0.20 rad`** | **`0.48 N·m`** (`std=0.03` on hips!) | Torque / Heading PD | `std=0.25` on wheels | **5-bar radial `J^T F_support`** |
| **HIMLoco (Go1)** | ~12 kg | Joint PD | `40.0` | `1.0` | `0.25 rad` | `10.0 N·m` | N/A | N/A | None |
| **MuJoCo-PG (Go1)** | ~12 kg | Joint PD | `35.0` | `0.5` | `0.50 rad` | — | N/A | N/A | None |

### Critical Quantitative Finding — Initial Hip Exploration Torque Shock in MC02 v3
- Raising `hip_kp` from `52 → 80 N·m/rad` for springless stiffness while keeping `hip_span = 0.45 rad` and uniform `initial_policy_std = 0.40` increases initial 1σ random hip torque perturbation from `8.9 N·m` to **`13.7 N·m`**.
- Combined with springless gravity-holding rear-hip `chassis_ff = -10.42 N·m` (`#35`; zero-action peak already `18.43 N·m`), a mere **`1.0–1.1σ` random hip sample immediately hits `24.1 N·m` and saturates the `26 N·m` working cap** (and triggers the `hip_sat_pen` hinge above `19.5 N·m` on virtually every initial step!).
- **Open-Source Proven Remedy:** `Gary-KU/wheelleg-rl` (same 5-bar 4-hip topology, same `leg_kp = 80.0`) explicitly uses **asymmetric per-joint `init_noise_std`** (`0.03` hips / `0.25` wheels) and tighter `hip_target_scale = 0.20 rad`. For MC02 v3, if updates 1–10 show `hip_torque_max_nm > 24 N·m` or slow Lv.0 bootstrap, initialize `log_std` asymmetrically to **`[0.22, 0.22, 0.22, 0.22, 0.42, 0.42]`** (cutting 1σ hip shock from `13.7 → 7.8 N·m`, keeping `10.4 + 7.8 = 18.2 N·m` safely below the `19.5 N·m` saturation hinge while preserving full wheel exploration!) — and/or tighten `hip_span` from `0.45 → 0.35 rad` (`±0.30 rad` already spans `z ∈ [0.350, 0.501] m`).

---

## 4. Reward Weight Scales Comparison (Raw & Normalized to Max Positive Task Reward)

> **Normalization Note:** `LeggedGym`, `HIMLoco`, `Tron1-WF`, `WLG`, `Diablo`, `MuJoCo-PG`, and `IsaacLab` multiply all config reward scales by `dt = 0.02 s` per step, whereas MC02 (`full_vehicle_env.py`) and `5Bar-WL` apply weights directly per control step. To compare relative emphasis accurately, the table lists **raw config scale** and **`[% of max positive step reward]`** (for MC02, max flat positive reward = `0.34 + 0.10 + 0.22 + 0.32 + 0.18 = 1.16/step`).

| Reward Component | MC02 v2 | MC02 v3 Springless | Tron1-WF (`max+≈11.5`) | WLG (`max+≈4.0`) | Diablo (`max+≈5.8`) | HIMLoco Go1 (`max+≈1.5`) | MuJoCo-PG Go1 (`max+≈2.1`) | IsaacLab G1 (`max+≈3.25`) |
|---|---|---|---|---|---|---|---|---|
| **Lin Vel Track** | `+0.34·exp(-3.2e²)` *(29%)* | `+0.34·exp(-3.2e²)` *(29%)* | `+4.0·exp(-e²/0.2)` *(+1.0 PBRS)* | `+1.0·exp(-e²/0.25)` + `+1.0·(exp(-e²/2.5)-1)` | `+1.0` + `+1.0` enhance | `+1.0·exp(-e²/0.25)` | `+1.0·exp(-e²/0.25)` | `+1.0·exp(-e²/0.25)` |
| **Ang Vel Track** | `+0.22·exp(-1.5e²)` *(19%)* | `+0.22·exp(-1.5e²)` *(19%)* | `+2.0·exp(-e²/0.25)` *(+0.2 PBRS)* | `+1.0·exp(-e²/0.25)` | `+0.8` | `+0.5·exp(-e²/0.25)` | `+0.5·exp(-e²/0.25)` | `+2.0·exp(-e²/0.25)` |
| **Orientation / Upright** | `+0.32·exp(-10(1-u))` *(28%)* | `+0.32·exp(-10(1-u))` *(28%)* | **`-12.0·\|g_xy\|²`** *(strong!)* | **`-10.0·\|g_xy\|²`** | **`-200.0·\|g_xy\|²`** | `-0.2·\|g_xy\|²` | `-5.0·\|g_xy\|²` | `-1.0·\|g_xy\|²` |
| **Base Height** | `+0.18·exp(-75e²)` *(22 on complex)* | `+0.18·exp(-75e²)` *(22 on complex)* | `-20.0·\|Δh\|` + `+4.0` nominal foot z | `+1.0·exp(-e²/0.001)` | `+1.0` + `+2.0` enhance | `-1.0·Δh²` | `0.0` | `0.0` |
| **Roll/Pitch Rate (`ω_xy`)** | `-0.035·\|ω_xy\|²` | `-0.035·\|ω_xy\|²` | `-0.3·\|ω_xy\|²` | `-0.05·\|ω_xy\|²` | `-0.05·\|ω_xy\|²` | `-0.05·\|ω_xy\|²` | `-0.05·\|ω_xy\|²` | `-0.05·\|ω_xy\|²` |
| **Vertical Vel (`v_z`)** | `-0.020·v_z²` (`-0.006` steps) | `-0.020·v_z²` (`-0.006` steps) | `-0.3·v_z²` | `-2.0·v_z²` | `-0.5·v_z²` | `-2.0·v_z²` | `-0.5·v_z²` | `0.0` |
| **Leg / Hip Symmetry** | `-0.020` (`-0.003` complex) `Δq²` | `-0.020` (`-0.003` complex) `Δq²` | `+0.5` `leg_sym` + **`-50·\|Δx\|` `-100·Δz²`** | `-0.1·(θ_L-θ_R)²` (`nominal_state`) | `-0.5·(θ_L-θ_R)²` | — | `+0.5` pose | `-0.1` joint dev |
| **Torque L2 (`τ²`)** | `-0.014·mean((τ/cap)²)` | **`-0.004·mean((τ/cap)²)`** | `-1.6e-4·sum(τ²)` | `-1e-4·sum(τ²)` | `-1e-5·sum(τ²)` | **`0.0`** *(replaced by power!)* | `-2e-4·(\|\|τ\|\|_2+\|\|τ\|\|_1)` | `-1.5e-7·sum(τ²)` |
| **Mechanical Power (`\|τ·q̇\|`)** | None | **`-0.0012·mean(\|τ·q̇\|)`** *(~3.8% @ cruise)* | `0.0` (`max_power=1000W`) | Implemented (`_reward_power`, scale opt) | Optional | **`-2e-5·sum(\|τ·q̇\|)`** *(~0.3%)* | **`-0.001·sum(\|τ·q̇\|)`** *(~3.3%)* | Optional |
| **Torque Saturation Margin** | None | **`-0.040·mean(max(0,u-0.75)²)`** | `soft_torque_limit=0.8` | `_reward_torque_limits` (`soft=1.0`) | `soft_torque_limit=1.0` | `soft_torque_limit=1.0` | None | Optional |
| **1st-Order Action Rate** | `-0.015·mean(Δa²)` | `-0.012·mean(Δa²)` | `-0.03·sum(Δa²)` | `-0.01·sum(Δa²)` | `-0.03·sum(Δa²)` | `-0.01·sum(Δa²)` | `-0.01·sum(Δa²)` | `-0.005·sum(Δa²)` |
| **2nd-Order Action Jerk** | None | **`-0.010` hips, `-0.002` wheels** | `-0.03·sum(Δ²a²)` | **`-0.01·sum(Δ²a_legs²)`** *(hips ONLY!)* | `-0.03·sum(Δ²a²)` | `-0.01·sum(Δ²a²)` (`smoothness`) | None | None |
| **Soft Joint / Diff Limit** | Only **after** crossing `[-1.2, 1.1]` (`0.04 rad` cliff!) | Same (`-0.15·min(1, exc/0.04)`) | `-2.0` (`soft=0.95`) | `-1.0` (`soft=0.97`, legs only) | `-1.0` (`soft=0.97`) | `soft=1.0` | `-1.0` (`soft=0.95`) | `-1.0` (`soft=0.95`) |
| **Alive / Termination** | Fail `-4.0` (~3.4 steps) | Fail `-4.0` (~3.4 steps) | Alive `+1.0` (`keep_balance`) | `only_pos=False`, `clip_single=1` | `only_pos=False` | `only_pos=False` | Term `-1.0` (`-100` G1) | Term `-200.0` (`-4.0/step`) |

### Key Reward Calibration Findings
1. **MC02 v3's 2nd-Order Jerk Split (`-0.010` hips / `-0.002` wheels) Is Strongly Validated:** `Wheel-Legged-Gym` (`legged_robot.py` L1677–1693) applies `_reward_action_smooth` **exclusively to leg joints and omits wheels**, proving fast wheel torque bandwidth must not be over-damped while leg chatter is suppressed.
2. **Soft Differential Guard Warning Buffer Is Missing (Directly Explains Lv.2 `guard_stops=10–14/upd` in `#31` & `#34`!):**
   - MC02 penalizes `guard_exc` only *after* `actual_diff` exceeds `[-1.20, +1.10]`, leaving a razor-thin **`0.04 rad` (2.3°)** window before instant `-4.0` termination!
   - Every single reference repo (`Tron1` `0.95`, `WLG` `0.97`, `MuJoCo-PG` `0.95`, `5Bar-WL` `soft_limit_margin=0.10 rad` in `rewards_flat.py` L102) places a **quadratic soft barrier `0.10–0.15 rad` INSIDE the hard limit**. Adding a soft buffer starting at `[-1.05, +0.95]` (`margin = 0.15 rad`) gives smooth repulsive gradients before the hard `hip_diff` stop ever triggers!
3. **Mechanical Power Weight (`-0.0012`) Check:** At `1.0 m/s` cruise (~`37 W` mean/actuator), MC02 v3's `mech_power_pen` costs `0.044/step` (`3.8%` of max positive reward) — tightly aligned with `MuJoCo-PG Go1` (`3.3%`), whereas `HIMLoco` uses a much lighter `0.3%`. If v3 hesitates to climb steps or shows high `vx_err`, reduce `0.0012 → 0.0005` (`~1.5%`).
4. **Orientation Kernel Sharpness:** MC02's `0.32 * exp(-10 * (1 - upright))` loses only `0.016` reward at `5.7°` tilt (`exp(-5·θ²)`). All three wheel-legged benchmarks (`Tron1 -12`, `WLG -10`, `Diablo -200`) add a direct quadratic **`-w * (up_x² + up_y²)`** penalty (`5Bar-WL`: `-4.0 * |g_xy|²`) so small pitch errors still produce crisp restoring gradients without saturating at large tilt.
5. **Stand-Still Drift Suppression (`zero_cmd_prob = 0.20`):** `MuJoCo-PG` (`stand_still = -1.0`), `WLG` (`_reward_stand_still`), and `Tron1` (`nominal_foot_position` scaled by `exp(-|v_cmd|²/0.5)`) specifically tighten pose/wheel damping when `|v_cmd| ≈ 0`. Adding a mild wheel-velocity penalty when `|cmd_vx| < 0.05 & |cmd_wz| < 0.05` prevents springless slow-creep on zero commands.

---

## 5. Springless 4-Motor Balance Engineering Tricks (Cross-Repo Synthesis)

1. **Gravity-Compensated Static Feedforward (Zero-Cost Equilibrium):**
   - **Open-source consensus:** `WLG-VMC` (`40 N`), `Diablo` (`60 N`), and `5Bar-WL` (`J^T F_support` radial Jacobian in `leg_control.py` L107–158) ALL inject analytic gravity feedforward so `action = 0` holds chassis weight passively.
   - **MC02 v3 status:** Already implemented via 1000-step PID settle -> symmetrized `[+8.292, -9.162, +8.292, -9.162] N·m`. **Upgrade path (v3.1+ if deep crouch/extend height tracking lags):** Currently `chassis_ff` is constant at `nom_hips`; per `v3_research_and_design.md` Part B, equilibrium torque shifts from `5.6 N·m` (extended `z=0.50 m`) to `10.4 N·m` (crouched `z=0.35 m`). Adding a simple **linear height-command feedforward adjustment** `ff(dh) = ff_0 * (1.0 - 2.4 * dh)` (or 1-line `q_hip`-dependent fit) tracks gravity across the full `±0.06 m` height span without forcing the policy to burn bias!
2. **Never Penalize Static Holding Torque (`τ²`) Heavily:**
   - `HIMLoco` sets `torques = 0.0` (uses `joint_power = -2e-5` only); `5Bar-WL` (`rewards_flat.py` L58–61) explicitly penalizes **torque rate** `-0.2 * |(τ_t - τ_{t-1}) / τ_cap|²` so static gravity-holding torque costs **exactly zero**!
   - **MC02 v3 status:** Already dropped `base_tau_pen` `0.014 → 0.004`, added `mech_power_pen` + `>75%` saturation hinge. If springless hips droop below target height (`h_err` biased negative), replace remaining `base_tau_pen` on hips (`c_tau[:, :4]`) with **applied torque-rate** `((c_tau - prev_c_tau) / torque_cap)²`!
3. **Wheel-Hip Coupling & Passive Wheel Damping:**
   - All three bipedal wheel-legged repos (`Tron1-WF`, `WLG`, `Diablo`) drive wheels with velocity-damped PD (`Kd_wheel = 0.3–0.8 N·m·s/rad`), providing natural viscous stabilization against downhill slope acceleration and inverted-pendulum overshoot.
   - MC02 uses pure torque control (`wheel_cmd = 4.2 * a`), which gives fast phase lead on flat ground but relies 100% on the policy to damp wheel runaway on slopes. If Lv.2 slopes show downhill overspeed, adding light virtual damping `wheel_cmd = 4.2 * a - 0.05 * w_wheel` (tunable `wheel_kd` parameter, default `0.0`) is a clean, hardware-deployable CAN-bus stabilization trick!
4. **Differential L-R Velocity Damping (`5Bar-WL` `leg_control.py` L44–50):**
   - `Gary-KU/wheelleg-rl` includes a clever passive-energy-dissipating `differential_kd` term that damps *only* L-R opposite hip velocities (`-kd_diff * (v_L - v_R)/2`), preventing roll-rocking wobble without slowing symmetric crouch/extend!
5. **Height-Independent Wheel-Foot Frame Alignment (`Tron1-WF` `wheelfoot_flat.py` L348–374):**
   - Tron1 penalizes fore-aft (`same_foot_x_position = -50`) and vertical (`same_foot_z_position = -100`) wheel-center offset in body frame on flat ground, preventing "scissor-leg" drifting where one leg drifts forward and the other backward (which triggers MC02's `hip_diff` guard!). Note MC02 already has `hip_asym` (`-0.020` flat / `-0.003` complex), which relaxes appropriately on uneven terrain.

---

## 6. Curriculum Promotion / Demotion Rules (Diagnosing Live Telemetry `#31` & `#34`)

### Live Evidence From MC02 v2 Telemetry (`#31`, `#34`, `#36`)
- At update `163`, MC02 v2 promoted globally `Lv.1 → Lv.2`, abruptly switching zone sampling from **`flat=100%` → `flat=25%, slopes=75%`**.
- **Immediate consequence (`#34`, `#36`):** `recent_success` collapsed **`77.8% → 18.8%`** (still only `26.0%` at upd `211` / `1.73M` steps!), `recent_return` crashed **`346.5 → 159.4`**, critic loss spiked **`5.25 → 18.95`**, `guard_stops` stayed elevated (`6–14/upd`), `flat` eval temporarily regressed `81.8% → 66.7%`, and even at `1.73M` steps **`slopes=0.0%` and `steps=0.0%`** remained completely unsolved!

### Open-Source Curriculum Comparison

| Mechanism | MC02 v2 & v3 | LeggedGym (`legged_robot.py` L421–453) | IsaacLab (`curriculums.py` L26–55) | WLG (`legged_robot.py` L766–848) |
|---|---|---|---|---|
| **Granularity** | Global scalar level `0..4` | **Per-env** `terrain_levels[env_id]` (`0..9`) | **Per-env** `terrain_levels[env_id]` | **Per-env** `terrain_levels[env_id]` (`0..9`) |
| **Promotion Rule** | `recent_succ >= 0.78` over `≥128` eps *(survival only, ignores `vx_err`!)* | `dist > env_length / 2` (`>4 m`) | `dist > terrain_size / 2` | `dist > env_length / 2` (`>4 m`) |
| **Demotion Rule** | **NONE** *(one-way trap!)* | `dist < 0.5 · \|v_cmd\| · T_ep` & `~move_up` | `dist < 0.5 · \|v_cmd\| · T_ep` & `~move_up` | **`rew_track_vx < 0.4 · max_rew`** & `~move_up` |
| **Forgetting Guard** | `zone_success_ema` (`1.35 - 0.7·ema`) *(amplifies failing zone, starves `flat`!)* | Solved max level wraps to **random lower level** | Solved max level wraps to **random lower level** | Solved max level wraps to **random lower level** |
| **Command Curriculum** | Tied rigidly to global level (`0.35 → 0.80 → 1.0`) | Independent: `vx_max += 0.5` when `rew_track_vx > 0.8·max` | Independent command range curriculum | Independent: `+0.05..0.45` when `>0.7·max`, **shrinks `-0.25` on `fail_ids`** |

### Critical Structural Bug Found in MC02 `_sample_zones()` (`full_vehicle_env.py` L391–406)
At `Lv.2`, base weights are `{"flat": 0.25, "slopes": 0.75}`, multiplied by `(1.35 - 0.70 * zone_success_ema[idx])`:
- When `flat` EMA is `0.85` and newly entered `slopes` EMA drops to `0.10`:
  - `flat` effective weight = `0.25 * (1.35 - 0.595) = 0.189` → **`16.5%`**!
  - `slopes` effective weight = `0.75 * (1.35 - 0.070) = 0.960` → **`83.5%`**!
- **Result:** The adaptive EMA formula *starves* `flat` down to `16.5%` right when `slopes` is failing, causing simultaneous catastrophic forgetting on `flat` AND `>80%` early-failure transitions that explode critic TD error!

### Recommended MC02 v3.1 Curriculum Fix (High ROI, Minimal Code Delta)
1. **Smooth Lv.2/Lv.3 base weights & floor solved zones:**
   - `Lv.2`: `{"flat": 0.45, "slopes": 0.55}` (instead of `0.25 / 0.75`); `Lv.3`: `{"flat": 0.25, "slopes": 0.40, "steps": 0.35}`; `Lv.4`: `{"flat": 0.15, "slopes": 0.30, "steps": 0.30, "rough": 0.10, "mixed": 0.15}`.
   - Clamp `flat` sampling probability `>= 0.20` at Lv.2–3 and `>= 0.12` at Lv.4 (mirrors `legged_gym` random-level wrap-back to eliminate flat forgetting!).
2. **Tracking-gated promotion + soft demotion hysteresis:**
   - Promote only when `recent_succ >= 0.78` **AND** rolling `vx_err_mean <= 0.25 m/s` (prevents promoting a standstill survival policy that hasn't learned velocity tracking yet!).
   - If `curriculum_level >= 2` and `len(history) >= 256` with `recent_succ < 0.35` (sustained collapse), temporarily step back 1 level (or blend `+25% flat` recovery mix) instead of grinding in collapse for 100+ updates.

---

## 7. Domain Randomization & Sensor Noise Benchmark

| DR / Noise Parameter | MC02 v2 & v3 | Tron1-WF | WLG (`Wheel-Legged-Gym`) | Diablo | HIMLoco | MuJoCo-PG (Go1 / BH) | IsaacLab (Velocity) |
|---|---|---|---|---|---|---|---|
| **Friction** | **Fixed (None!)** | `[0.2, 1.6]` | `[0.1, 2.0]` | `[0.1, 2.0]` | `[0.2, 1.25]` | `[0.4, 1.0]` | `[0.8, 0.8]` (startup rand) |
| **Restitution** | Fixed | `[0.0, 1.0]` | `[0.0, 1.0]` | `[0.0, 1.0]` | `[0.0, 1.0]` (off) | Fixed | `[0.0, 0.0]` |
| **Mass / Payload** | `±1.2 kg` *(pure vertical `F_z` only!)* | `[-0.5, +2.0] kg` (true mass) | `[-2.0, +3.0] kg` (true mass) | `[-2.0, +3.0] kg` | `[-1.0, +2.0] kg` | `±1 kg` torso + `×[0.9, 1.1]` all links | `[-5.0, +5.0] kg` |
| **CoM Offset (`x,y,z`)** | **None!** | **`[±3, ±2, ±3] cm`** | **`[±5, ±5, ±5] cm`** | **`[±5, ±5, ±5] cm`** | **`±5 cm`** | **`±5 cm`** (Go1) | Event opt |
| **Inertia Scale** | None | `[0.8, 1.2]` | `[0.8, 1.2]` | `[0.8, 1.2]` | `link_mass [0.9, 1.1]` | `dof_armature [1.0, 1.05]` | Event opt |
| **Motor Strength** | `±12%` (`[0.88, 1.12]`) | `±20%` (`[0.8, 1.2]`) | `±10%` (`[0.9, 1.1]`) | `±10–20%` | `±10%` (`[0.9, 1.1]`) | Frictionloss `×[0.9, 1.1]` | Actuator rand |
| **PD Gains (`Kp, Kd`)** | `±12%` (`[0.88, 1.12]`) | `±20%` (`[0.8, 1.2]`) | `±10%` (`[0.9, 1.1]`) | `±10–20%` | `±10%` (`[0.9, 1.1]`) | Fixed XML | Actuator rand |
| **Default Joint Offset** | **None!** | **`±0.05 rad`** | **`±0.05 rad`** | **`±0.02–0.05 rad`** | Init `×[0.5, 1.5]` | **`±0.05 rad`** (`qpos0`) | `×[0.5, 1.5]` |
| **Action / Obs Delay** | `0–20 ms` obs + `0–20 ms` act | `0–20 ms` act | `0–10 ms` act | `0–5 ms` act/joint/IMU | `delay = True` | Latency wrapper | Delay buffer |
| **Action Inertia / Noise** | None | None | None | `inertia=0.1, noise=0.02` | None | None | None |
| **External Push (`Δv`)** | **`0.06 m/s`** *(0.024 @ Lv.0, every 3.5s)* | **`1.0 m/s`** (every 7s) | **`2.0 m/s`** (every 7s) | **`2.0 m/s`** (every 7–8s) | **`1.0 m/s`** (16s) + **`±30 N`** (8s) | **`0.1–2.0 m/s`** (BH) / **`3.0 m/s`** (Go1) | **`0.5 m/s`** (10–15s) |
| **IMU Tilt / Offset** | Init tilt `±0.045 rad` | Bias `±1.2°` (`0.021 rad`) | — | — | — | — | — |
| **Obs Noise (`gyro / up / q / dq`)** | `0.05 / 0.02 / 0.02 / 0.15` (Gaussian σ) | `0.2 / 0.05 / 0.01 / 1.5` (×1.5 Unif) | `0.2 / 0.05 / 0.01 / 1.5` (Unif) | `0.2 / 0.05 / 0.05 / 1.0` (Unif) | `0.2 / 0.05 / 0.01 / 1.5` (Unif) | `0.2 / 0.05 / 0.03 / 1.5` (Unif) | `0.2 / 0.05 / 0.01 / 1.5` (Unif) |

### Key Sim2Real DR Upgrades Tailored to MuJoCo `rollout`
1. **Zero-Overhead Per-Env CoM Offset Trick (Crucial for 2-Wheel Inverted Pendulum!):** Because `mujoco.rollout` shares one `MjModel` across envs, `body_ipos` cannot vary per env — **but** `controls[:, :, off+3 : off+5]` (`xfrc_applied` roll/pitch torque on `base_body`) is ALREADY per-env! Injecting a constant per-episode torque `[m*g*dy, -m*g*dx]` (`dx, dy ~ U(-0.025, 0.025) m`) accurately mimics `±2.5 cm` CoM shift at **zero extra compute**!
2. **Curriculum-Ramped Push Impulse:** Keep `push_impulse = 0.06 m/s` at Lv.0–1 so springless standing bootstraps cleanly, then ramp linearly to **`0.25–0.45 m/s`** across Lv.2–4 (bridging the `8×–33×` gap vs open-source Sim2Real standards!).
3. **Per-Env Hip Zero-Offset (`±0.03 rad`) & Rollout-Boundary Ground Friction DR:** Randomize `hip_zero_offset` per env on reset (1 line in `_chassis_motor_torques` + `_compute_raw_frame`) to match `Tron1`/`WLG`/`MuJoCo-PG`. For tire-ground friction in `mujoco.rollout`, perturb `m.geom_friction[ground_geoms, 0]` across `[0.45, 1.35]` every `N` updates (or randomize wheel torque-slip ceiling per env at Lv.3–4).

---

## 8. Prioritized Tuning Recommendations & Live Hot-Adjust Playbook (`@neon-strategist`)

> Do **not** block initial v3 deployment for these; deploy v3 first, observe live telemetry from `@neon-telemetry`, and trigger the exact hot-adjust patches below based on observed bottlenecks.

### Tier P0 — Highest-ROI Hot-Adjustments (Monitor in Updates 1–30 of v3)

| ID | Telemetry Trigger (from `@neon-telemetry`) | Root Cause (Benchmark-Backed) | Exact Minimal Patch Spec | Resume vs Clean Sub-Run |
|---|---|---|---|---|
| **P0-1** | **Lv.0 springless struggles to stand OR `hip_torque_max_nm > 24 N·m` OR `guard_stops > 3/upd` in upd 1–15** | Uniform `init_policy_std=0.40` with `hip_kp=80, hip_span=0.45` injects `13.7 N·m` 1σ shocks atop `9.2 N·m` FF (`5Bar-WL` uses `8×` smaller hip std). | Change `ActorCritic.log_std` init from uniform `0.40` to per-joint **`[0.22, 0.22, 0.22, 0.22, 0.42, 0.42]`** (and optionally `hip_span: 0.45 → 0.35`). | Clean sub-run (`v3_1`) if triggered < upd 20 |
| **P0-2** | **`guard_stops` rises `>= 5/upd` (especially entering Lv.2 slopes)** | Hard `0.04 rad` differential cliff with zero interior warning (`Tron1`/`WLG`/`5Bar-WL` use `0.10–0.15 rad` soft margin). | Add interior soft buffer in `full_vehicle_env.py`: `soft_exc = max(0, actual_diff - (hip_diff_max - 0.15), (hip_diff_min + 0.15) - actual_diff)` → penalty `-0.08 * (soft_exc / 0.15)**2`. | `--resume` compatible (reward-only change) |
| **P0-3** | **`approx_kl` spikes `>0.03` repeatedly OR `aux_wm_loss` oscillates after replay fills** | Dual-optimizer contention on `net.encoder` (`PPO opt` + `48× enc_aux_opt` vs detached/L2-normed encoder in `HIMLoco`/`Tron1`/`WLG`). | (a) Add `F.normalize` or `nn.LayerNorm(32)` after `net.encoder` (new run) OR (b) keep `wm_opt` at `48` updates (preserving T4 saturation!) while stepping `enc_aux_opt` only every 3rd–4th WM step (`12–16` enc updates/iter, `--resume` compatible!). | (b) `--resume` compatible |

### Tier P1 — Curriculum & Terrain Performance (Monitor Entering Lv.2–4)

| ID | Telemetry Trigger | Root Cause | Exact Minimal Patch Spec | Resume vs Clean Sub-Run |
|---|---|---|---|---|
| **P1-1** | **Post-Lv.2 return collapse (`recent_success < 45%`) or `flat` eval regression (`>10%` drop)** *(already observed in v2 `#34`!)* | Instant `100%→25%` flat drop + EMA starvation (`16.5%` flat) + one-way curriculum without `vx_err` gate or demotion (`LeggedGym`/`WLG`/`IsaacLab`). | Smooth Lv.2 weights to `{"flat": 0.45, "slopes": 0.55}`, floor `flat >= 0.20` at Lv.2–3, require `vx_err_mean <= 0.25` to promote, add soft demotion if `recent_succ < 0.35` over 256 eps. | `--resume` compatible |
| **P1-2** | **Slopes/steps lagging (`vx_err > 0.30` or `h_err` sagging negative)** | `mech_power_pen = 0.0012` (`~3.8%` task reward) slightly heavy for dynamic step climbing vs `HIMLoco` (`0.3%`); static `base_tau_pen` discourages crouch/climb torque. | Lower `mech_power_pen: 0.0012 → 0.0006`; replace hip `base_tau_pen` with torque-rate `-0.006 * mean(((c_tau - prev_c_tau)/cap)²)` (`5Bar-WL` trick); add height-dependent FF `ff * (1 - 2.4 * cmd_dh)`. | `--resume` compatible |
| **P1-3** | **Entropy collapses `< 0.35` before Lv.3 OR late-stage return jitter at Lv.3–4** | `entropy_coef=0.003` slightly lower than `IsaacLab`/`5Bar-WL` (`0.005`) / `RSL-RL` (`0.01`); fixed `desired_kl=0.01` vs `WLG` `kl_decay`. | If early collapse: raise `entropy_coef: 0.003 → 0.006`. If late Lv.3–4 jitter: decay `desired_kl: 0.01 → 0.005` (`WLG` schedule). | `--resume` compatible |

### Tier P2 — Sim2Real Robustness Hardening (Once Lv.3–4 Eval Success > 75%)

| ID | Goal | Open-Source Standard | Exact Minimal Patch Spec |
|---|---|---|---|
| **P2-1** | **Disturbance & CoM Robustness** | `Tron1`/`WLG`/`Diablo`/`HIMLoco`: `±3–5 cm` CoM + `0.5–2.0 m/s` pushes. | Ramp `push_impulse` `0.06 → 0.30 m/s` at Lv.3–4; inject zero-cost per-env CoM pitch/roll torque `[m*g*dy, -m*g*dx]` (`±2.5 cm`) via `xfrc_applied`. |
| **P2-2** | **Encoder Zero-Point & Wheel Damping** | `Tron1`/`WLG`/`MuJoCo-PG`: `±0.05 rad` joint zero offset; `Tron1`/`WLG`/`Diablo`: wheel velocity damping. | Add per-env `±0.03 rad` hip zero offset on reset; test light `wheel_kd = 0.05 N·m·s/rad` + `stand_still` wheel velocity penalty if real-world zero-cmd drift appears. |
| **P2-3** | **Ground Friction Randomization** | All 6 benchmarks randomize friction (`[0.2, 1.6]`). | Perturb `m.geom_friction[ground, 0] ~ U(0.45, 1.35)` every 10 iterations (safe across `mujoco.rollout` thread pool). |

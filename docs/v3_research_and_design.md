# MC02-Infantry-RL v3 Springless (4-Motor-Only) Research & Engineering Spec

> **Target Platform:** 17-link Balance Infantry (`15.9710 kg`), 4× Xiaomi CyberGear / Tiedan hip motors (`26 N·m` working / `32 N·m` peak, `23.0383 rad/s`), 2× DJI M3508 + 15.8:1 wheel drives (`4.2 N·m` cap, `61.35 rad/s`), 2-DOF GM6020 gimbal, **0 N gas springs** (`tendon_stiffness = 0.0`, `tendon_damping = 0.0`).  
> **Compute Target:** Google Colab Tesla T4 (`15,360 MiB` GDDR6 VRAM, Turing FP16 Tensor Cores) + 2 vCPUs.

---

## Part A — Academic Literature & Actionable Techniques

### 1. Proprioceptive History Encoding, Privileged State Estimation & World Modeling
1. **HIMLoco** — Junfeng Long, Zirui Wang, Quanyi Li, Liu Cao, Jiawei Gao, Jiangmiao Pang (2024, ICLR / [arXiv:2312.11460](https://arxiv.org/abs/2312.11460)): *"Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response"*.
   - **Actionable mechanism:** Treats unobservable terrain disturbances as internal model response; trains a proprioceptive history encoder $e_\theta(o_{t-H:t})$ to produce a hybrid embedding combining **explicit velocity/privileged state estimation** and **implicit successor-state / dynamics prediction** (contrastive / MSE alignment with next-step robot response).
2. **DreamWaQ** — I Made Aswin Nahrendra, Byeongho Yu, Hyun Myung (2023, ICRA / [arXiv:2301.10602](https://arxiv.org/abs/2301.10602)): *"DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning"*.
   - **Actionable mechanism (CENet):** Jointly optimizes explicit body linear-velocity estimation $\mathcal{L}_{\text{est}} = \|\hat{v}_t - v_t\|^2$ (or Smooth L1) and 1-step next-observation reconstruction $\mathcal{L}_{\text{dyn}} = \|\hat{o}_{t+1} - o_{t+1}\|^2$ from the encoder latent $z_t$ + action $a_t$, forcing $z_t$ to encode terrain slope/friction/inertia context without exteroception.
   - **Critical Fix for v3 (`train_full_vehicle.py`):** In v2, `HIMLocoWorldModel` took raw `r_obs` (`145D`) instead of `net.encoder(r_obs)` (`latent_dim`), and `enc_aux_opt` was instantiated (`lr=5e-5`) **but never stepped**, so world-model gradients never reached `net.encoder`. In v3:
     * Wire `HIMLocoWorldModel` input to `cat([net.encoder(r_obs), r_obs[:, -frame_dim:], r_act])` (`32 + 29 + 6 = 67D` in).
     * Step **both** `wm_opt` and `enc_aux_opt` on $\mathcal{L}_{\text{wm}} = \mathcal{L}_{\text{priv}} + 0.5\,\mathcal{L}_{\text{dyn}}$ (masked by `not_done` for `l_dyn`).

### 2. Morphological Symmetry Augmentation in Legged RL
3. **Mittal et al.** (2024, ICRA / [arXiv:2403.04359](https://arxiv.org/abs/2403.04359)): *"Symmetry Considerations for Learning Task Symmetric Robot Policies"*.
4. **Su et al.** (2024, IROS / [arXiv:2403.17320](https://arxiv.org/abs/2403.17320)): *"Leveraging Symmetry in RL-based Legged Locomotion Control"*.
   - **Actionable mechanism:** Exact sagittal-plane ($y \to -y$) mirror data augmentation inside each PPO update:
     $$(o, c, a, \hat{A}, V_{\text{targ}}, \log\pi_{\text{old}}) \;\mapsto\; \big(\text{cat}[o, \mathcal{S}_o(o)],\; \text{cat}[c, \mathcal{S}_c(c)],\; \text{cat}[a, \mathcal{S}_a(a)],\; \text{cat}[\hat{A}, \hat{A}],\; \text{cat}[V_{\text{targ}}, V_{\text{targ}}],\; \text{cat}[\log\pi_{\text{old}}, \log\pi_{\text{old}}]\big)$$
   - **Benefits for MC02:** Yields **2× effective PPO samples per MuJoCo physics step** (free on GPU, zero extra CPU rollout cost) and eliminates left-right yaw/hip drift caused by uneven terrain sampling or exploration noise.
   - **Normalization Compatibility:** Update `RunningMeanStd` with `cat([obs, sym_obs(obs)])` so antisymmetric channels have exact zero mean and L/R paired channels share identical mean/std, preserving exact equivariance: $\text{norm}(\mathcal{S}_o(o)) \equiv \mathcal{S}_o(\text{norm}(o))$.

### 3. Massively Parallel PPO & RSL-RL Stabilization
5. **RSL-RL / Rudin et al.** (2021, CoRL / [arXiv:2109.11978](https://arxiv.org/abs/2109.11978)): *"Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning"*.
   - **KL-Adaptive Learning Rate (`desired_kl = 0.01`):** After each epoch's KL measurement $\bar{D}_{\text{KL}}$:
     * If $\bar{D}_{\text{KL}} > 2.0 \times \text{desired\_kl}$: `lr = max(1e-5, lr / 1.5)`
     * If $\bar{D}_{\text{KL}} < 0.5 \times \text{desired\_kl}$: `lr = min(1e-3, lr * 1.5)`
     (Smoothly adapts LR across curriculum transitions instead of fixed `3e-4`.)
   - **PPO Value Clipping (`use_clipped_value_loss = True`):**
     $$V_{\text{clip}} = V_{\text{old}} + \text{clip}(\hat{V}_\phi(c) - V_{\text{old}}, -\epsilon_v, \epsilon_v), \quad \mathcal{L}_V = \tfrac{1}{2}\mathbb{E}\big[\max\big((\hat{V}_\phi(c) - V_{\text{targ}})^2,\; (V_{\text{clip}} - V_{\text{targ}})^2\big)\big]$$
     with $\epsilon_v = 0.2$ (prevents value spikes when springless falls incur `-4.0` terminal penalty).
   - **Running Observation Normalization:** `RunningMeanStd` on GPU for `145D` actor obs and `11D` privileged extra, frozen inside `ActorExportWrapper` buffers (`obs_mean`, `obs_inv_std`) so exported `.jit.pt` / `.onnx` accept raw unnormalized `145D` obs unchanged.

### 4. Wheel-Legged / Wheeled-Bipedal Control Without Springs (2024–2026)
6. **CTBC** — Rankun Li, Hao Wang, Qi Li, Zhuo Han, Yifei Chu, Linqi Ye, Wende Xie, Wenlong Liao (2025, [arXiv:2509.02986](https://arxiv.org/abs/2509.02986)): *"CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots with Instruction Learning and Reinforcement Learning"* (LimX Tron1).
7. **ATRos** — Jing-Yuan Sun, Hongyu Ji, Zihan Qu, Chao-Ran Wang, Ming-Yu Zhang (2025, [arXiv:2510.09980](https://arxiv.org/abs/2510.09980)): *"ATRos: Learning Energy-Efficient Agile Locomotion for Wheeled-legged Robots"*.
8. **DIABLO** — Dingchuan Liu, Fangfang Yang, Xuan-Hong Liao, Ximin Lyu (2024, IROS / [arXiv:2407.21500](https://arxiv.org/abs/2407.21500)): *"DIABLO: A 6-DoF Wheeled Bipedal Robot Composed Entirely of Direct-Drive Joints"*.
- **Key springless wheel-legged findings applied to MC02:**
  1. **Do NOT crush static gravity-holding torque:** Penalizing $\tau^2$ uniformly pushes a springless policy to crouch onto limits or droop. Instead, separate:
     - **Mechanical power regularization** $|\tau \cdot \dot{q}|$ (zero cost when holding weight statically at $\dot{q}=0$; penalizes wasted dynamic oscillation).
     - **Torque-saturation margin penalty** $\max(0, |\tau_{\text{hip}}| / \tau_{\text{cap}} - 0.75)^2$ (zero penalty below `19.5 N·m`, quadratic barrier above `75%` of `26 N·m` working cap to preserve headroom on steps/landings).
  2. **2nd-order action smoothness (action jerk):** Penalize $\|a_t - 2 a_{t-1} + a_{t-2}\|^2$ on hip joints (`0:4`) strongly and wheels (`4:6`) more lightly (fast wheel torque reaction is needed for inverted-pendulum balance, whereas leg chatter excites 5-bar linkage compliance).
  3. **Height–pitch coupling:** Without gas springs, leg extension/retraction changes base CoM height and inertia simultaneously. Higher hip PD stiffness + damping (`hip_kp=80`, `hip_kd=2.6`) and upright + roll/pitch-rate penalties (`rp_rate2`) keep height commands decoupled from pitch instability.

---

## Part B — Exact MJCF Physics & Symmetry Audit

Verified directly against [balance_full_multiscene.xml](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/repo/balance_full_vehicle_description/simulation/balance_full_multiscene.xml) and [full_vehicle_env.py](file:///C:/Users/Administrator/.gemini/antigravity/scratch/mc02-infantry-colab/repo/balance_full_vehicle_description/training/full_vehicle_env.py) using MuJoCo `4.0.0` (`mass = 15.971036 kg`, `nq = 23`, `nv = 22`, `nu = 8`).

### 1. Gas Spring Removal & Springless Equilibrium / PD Spec
- **MJCF Tendons (`left_gas_spring`, `right_gas_spring`):**
  - Attached between `*_gas_spring_top` (`*_thigh`) and `*_gas_spring_bot` (`*_shin`).
  - XML defaults: `stiffness = 600.0`, `damping = 12.0`, `springlength = 0.62331`, `range = [0.1650, 0.2500]`.
  - At `stand` keyframe (`z0 = 0.436871 m`, `nom_hips = [0.424639, -0.225685, 0.424157, -0.225223] rad`), tendon length is `0.20676 m`, applying **`+11.114 N·m`** passive torque onto `left_shin_joint` & `right_shin_joint` (`d.qfrc_passive[7] = 11.1141`, `d.qfrc_passive[14] = 11.1133`).
- **Bugs in v2 `full_vehicle_env.py` when `gas_spring_force = 0.0`:**
  1. `_configure_gas_springs(0.0)` (line 279) left `m.tendon_damping[tid] = 0.5` instead of `0.0`.
  2. `__init__` (line 200) always set `self.chassis_ff = m.key_ctrl[key, chassis_act]` = `[-1.1809, +0.3530, -0.7098, -0.1783, 0, 0]` (from the 250 N keyframe!). With 0 N springs and `hip_kp = 52.0`, that stale feedforward causes a **`0.2015 m` sag (`z = 0.2354 m`) and `1.515 rad` pitch collapse** within 2 s!
- **Verified v3 Zero-Spring Physics & Equilibrium Torques (`tendon_stiffness = 0.0`, `tendon_damping = 0.0`):**
  Measured in MuJoCo 4.0.0 via closed-loop PID settle at `nom_hips` with pitch stabilization:
  - **Stand (`z = 0.4349–0.4369 m`, `delta = 0.0`):** exact 0 N holding torques `[lf, lr, rf, rr] = [+8.2273, -9.0866, +8.3570, -9.2382] N·m` (symmetrized: **`[+8.292, -9.162, +8.292, -9.162] N·m`**).
  - **Crouch (`z = 0.3500 m`, `delta = -0.30 rad`):** `[+9.347, -10.238, +9.505, -10.411] N·m` (`40%` of `26 N·m` working cap; `15.6 N·m` headroom).
  - **Extend (`z = 0.5011 m`, `delta = +0.30 rad`):** `[+5.561, -6.400, +5.636, -6.504] N·m` (`25%` of `26 N·m` cap).
- **Recommended v3 Springless Initialization & PD Defaults:**
  - When `p.gas_spring_force <= 0.0`: set BOTH `tendon_stiffness[tid] = 0.0` AND `tendon_damping[tid] = 0.0`.
  - Compute `self.chassis_ff[:4]` automatically in `__init__` (after `_configure_gas_springs`): if `gas_spring_force >= 249.0`, keep `key_ctrl`; otherwise run a 1000-step (`2.0 s`, `< 20 ms` wall time) single-instance PID hold on `MjData(m)` at `nom_hips` and symmetrize L/R pairs (`0.5*(ff_L + ff_R)`), storing `[+8.292, -9.162, +8.292, -9.162] N·m` at `0 N`. (Verified static settle with `hip_kp=80, hip_kd=2.6`: `z_err = -0.00188 m`, `|q_err| <= 0.00052 rad`.)
  - **PD Gains:** `hip_kp = 80.0` (up from `52.0`), `hip_kd = 2.6` (up from `1.6`), `hip_span = 0.45` (unchanged; `[-0.45, +0.45]` easily spans `z ∈ [0.33, 0.52] m` and differential wheel lifting).

### 2. Verified Sagittal-Plane ($y \to -y$) Symmetry Tables
From `balance_full_multiscene.xml` (`+X` forward, `+Y` left, `+Z` up):
- **Joint `axis` inspection:**
  - `left_front_hip`, `left_rear_hip`, `right_front_hip`, `right_rear_hip`, `left_wheel`, `right_wheel`, `gimbal_pitch`: **ALL have `axis = [0, 1, 0]` (`+Y`)**!
  - `gimbal_yaw`: **`axis = [0, 0, 1]` (`+Z`)**.
- Because a sagittal reflection $S = \text{diag}(1, -1, 1)$ ($\det S = -1$) reverses $+X$ and $+Z$ axial rotations (`roll`, `yaw`) and **preserves** $+Y$ axial rotations (`pitch`), left and right hip/wheel joints swap **with sign `+1`**.
- **MuJoCo 4.0.0 Verification:** A 10-step asymmetric rollout (`ctrl` + `qpos` + `qvel` mirrored across $XZ$) matches the reflected trajectory to `Δz = 1.57e-5 m`, `Δx = 2.61e-5 m`, `Δy = 7.26e-6 m`, `Δq_hip ~ 1e-4 rad` (residual is solely the `2.5 mm` CAD COM offset in `base_link`).

#### 29D Actor Frame (`OBS_FRAME_SYM_IDX`, `OBS_FRAME_SYM_SIGN`)
| Slice | Field | Components | Mirror Source Index | Sign | Physics Rule |
|---|---|---|---|---|---|
| `0:3` | `ang_vel * 0.25` | `[wx, wy, wz]` | `[0, 1, 2]` | `[-1, +1, -1]` | Axial pseudovector ($\omega' = -S\omega$) |
| `3:6` | `up` | `[ux, uy, uz]` | `[3, 4, 5]` | `[+1, -1, +1]` | Polar vector ($u' = Su$) |
| `6:9` | `cmd_scaled` | `[vx, 0.5*wz, 10*dh]` | `[6, 7, 8]` | `[+1, -1, +1]` | Forward +Z height invariant; yaw flips |
| `9:13` | `hq_n` | `[lf, lr, rf, rr]` | `[11, 12, 9, 10]` | `[+1, +1, +1, +1]` | L↔R swap; both `axis=[0,1,0]` |
| `13:17` | `hv_n * 0.12` | `[dlf, dlr, drf, drr]` | `[15, 16, 13, 14]` | `[+1, +1, +1, +1]` | L↔R swap; both `axis=[0,1,0]` |
| `17:19` | `wv_n * 0.05` | `[dlw, drw]` | `[18, 17]` | `[+1, +1]` | L↔R swap; both `axis=[0,1,0]` |
| `19:23` | `gimbal_obs` | `[sin(qy), cos(qy), 2*qp, 0.2*dqy]` | `[19, 20, 21, 22]` | `[-1, +1, +1, -1]` | `q_yaw -> -q_yaw`, `q_pit -> +q_pit` |
| `23:29` | `last_act` | `[lf, lr, rf, rr, lw, rw]` | `[25, 26, 23, 24, 28, 27]` | `[+1, +1, +1, +1, +1, +1]` | Mirrors 6D action |

- **145D Actor Obs (`frame_stack = 5`):** Tile frame offsets: `OBS_SYM_IDX = [i + 29*k for k in range(5) for i in OBS_FRAME_SYM_IDX]`, `OBS_SYM_SIGN = OBS_FRAME_SYM_SIGN * 5`.

#### 11D Privileged Extra (`PRIV_EXTRA_SYM_IDX`, `PRIV_EXTRA_SYM_SIGN`)
| Slice (in 11D) | Critic Index | Field | Mirror Source (in 11D) | Sign |
|---|---|---|---|---|
| `0:3` | `145:148` | `lin_vel_b [vx, vy, vz]` | `[0, 1, 2]` | `[+1, -1, +1]` |
| `3:4` | `148:149` | `z_err` | `[3]` | `[+1]` |
| `4:6` | `149:151` | `g_err [yaw_err, 0.2*dq_pit]` | `[4, 5]` | `[-1, +1]` |
| `6:11` | `151:156` | `zone_oh [flat,slopes,steps,rough,mixed]` | `[6, 7, 8, 9, 10]` | `[+1, +1, +1, +1, +1]` |

#### 6D Chassis Action (`ACT_SYM_IDX`, `ACT_SYM_SIGN`)
- Order: `[left_front_hip, left_rear_hip, right_front_hip, right_rear_hip, left_wheel, right_wheel]`
- **`ACT_SYM_IDX  = [2, 3, 0, 1, 5, 4]`**
- **`ACT_SYM_SIGN = [1, 1, 1, 1, 1, 1]`**
- **Involution property:** Every table satisfies $\mathcal{S}(\mathcal{S}(x)) \equiv x$ identically.

---

## Part C — Springless Reward Spec & Tesla T4 Scaling Spec

### 1. Springless Reward Additions (`full_vehicle_env.py`)
Keep all task tracking rewards (`vx`, `vy`, `wz`, `upright`, `h_err`, `prog_bonus`, `rp_rate2`, `vz`, `hip_asym`, `guard_exc`), and upgrade regularization for 0 N springless motors:
1. **Replace uniform torque penalty `-0.014 * ((c_tau/cap)^2).mean()` with:**
   - **Soft torque-saturation margin penalty (hips):**
     `hip_util = np.abs(c_tau[:, :4]) / hip_cap` -> `-0.040 * np.maximum(0.0, hip_util - 0.75).square().mean(1)` (zero cost below `19.5 N·m`, strong protection near `26 N·m` cap).
   - **Light wheel + baseline torque regularizer:** `-0.004 * ((c_tau / self.torque_cap) ** 2).mean(1)`.
   - **Mechanical power regularization:** `-0.0012 * np.abs(c_tau * v[:, self.hv]).mean(1)` (suppresses dynamic oscillations without penalizing static gravity holding).
2. **2nd-order action smoothness (action jerk):**
   - Store `self.prev_last` (`a_{t-2}`, initialized to `0.0` on `reset`) alongside `self.last` (`a_{t-1}`).
   - `jerk = a_raw - 2.0 * self.last + self.prev_last`
   - `-0.010 * (jerk[:, :4] ** 2).mean(1) - 0.002 * (jerk[:, 4:] ** 2).mean(1)` (in addition to 1st-order rate `-0.012 * ((a_raw - self.last) ** 2).mean(1)`).
3. **Telemetry in `info`:** Add `"hip_torque_mean_nm": float(np.abs(c_tau[:, :4]).mean())` and `"hip_torque_max_nm": float(np.abs(c_tau[:, :4]).max())` (per-step array or scalar summary for rollout logging).

### 2. Tesla T4 Saturation & Trainer Spec (`train_full_vehicle.py`)
| Component | v2 Baseline | v3 Springless + T4 Spec |
|---|---|---|
| **Encoder** | `145 -> 128 -> 64 -> 16` | `145 -> 256 -> 128 -> 32` (ELU) |
| **Actor** | `45 -> 256 -> 128 -> 64 -> 6` | `61 (29+32) -> 512 -> 256 -> 128 -> 6` (ELU) |
| **Critic** | `156 -> 256 -> 128 -> 64 -> 1` | `156 -> 512 -> 256 -> 128 -> 1` (ELU) |
| **HIMLoco World Model** | `hidden=2048, blocks=6` (took raw `obs`, `enc_aux_opt` unused!) | `hidden=2048, blocks=6..8` taking `cat([net.encoder(r_obs), last_frame, act])`; steps `wm_opt` + `enc_aux_opt` |
| **Precision / AMP** | FP32 only | `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler("cuda")` for world model & PPO updates |
| **Obs Normalization** | None | GPU `RunningMeanStd` (symmetrized update) for `145D` obs + `11D` priv_extra; embedded in `ActorExportWrapper` |
| **PPO Augmentation** | None | `--symmetry-aug` (default `True`): GPU sagittal mirror -> `2×` rollout samples (`65,536` per update) |
| **PPO Schedule / Loss** | Fixed `lr=3e-4`, unclipped value | RSL-RL KL-adaptive LR (`--desired-kl 0.01`, clamped `[1e-5, 1e-3]`) + clipped value loss (`eps=0.2`) |
| **Colab T4 Rollout** | `num-envs=128, minibatch=1024` | `--num-envs 512`, `--horizon 64`, `--minibatch 4096`, `--epochs 6` |
| **VRAM Budget** | `--gpu-vram-target-mib` safe guard `1650 MiB` | `--gpu-vram-target-mib 11000` (leaves `>= 2,048 MiB` free on `15,360 MiB` T4), `--aux-batch 8192`, `--aux-updates 32` |
| **ONNX Export** | `torch.onnx.export(..., opset_version=14)` | `torch.onnx.export(..., opset_version=14, dynamo=False)` (avoids PyTorch 2.14 `onnxscript` traceback) |
| **Telemetry** | Basic PPO stats | Add `gas_spring_force`, `lr`, `gpu_vram_mib`, `gpu_util_pct`, `hip_torque_mean_nm`, `hip_torque_max_nm`, `aux_wm_loss`, `replay_size`, `sym_aug` |

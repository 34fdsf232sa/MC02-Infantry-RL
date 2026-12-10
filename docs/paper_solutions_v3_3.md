# Paper-Backed Solutions for MC02-Infantry-RL `v3.3` (`steps`, `slopes`, & Continuous DR/Curriculum)

> **Live Baseline Diagnosed (RTX 4090 `v3.2.1` 0N Springless, `#179`, `#182`, `#183`, `#188`):**  
> At `6.39M` steps (`Eval #195`), `v3.2.1` hit **`eval_return = 394.93`**, **`eval_success = 80.0% (32/40)`**, **`vx_err = 0.1692 m/s`**, **`h_err = 2.98 cm`**, with `flat = 100%`, `rough = 100%`, `mixed = 100%`, **`slopes = 75.0%`** (swung `20%–100%` during Lv.2 DR transition), and **`steps = 33.3% (3/9)` — accounting for 6 of the 8 remaining eval failures**.  
> **Scope & Verification:** All citations, equations, and ablations below were extracted directly from raw arXiv API metadata and full-text HTML (`200 OK`) and cross-checked against `v3_springless/full_vehicle_env.py`, `v3_springless/train_full_vehicle.py`, and `simulation/scene_generator_full.py`.

---

## 1. Verified Literature Matrix

| Short ID | Paper Title, Authors & Venue | Exact URL | Core Mechanism Applicable to MC02 |
|---|---|---|---|
| **CTBC** | R. Li, H. Wang, Q. Li, Z. Han, Y. Chu, L. Ye, W. Xie, W. Liao, *"CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots with Instruction Learning and Reinforcement Learning"* (2025 / v3 Feb 2026) | [arXiv:2509.02986](https://arxiv.org/abs/2509.02986) | Wheel-spin penalty, opposite-vel anti-kickback, 3-frame contact-triggered climbing rewards, Stage I→II leg-split relaxation, annealed feedforward lift pulse (86% on 20 cm stairs, 100% on 8–12 cm). |
| **Chamorro24** | S. Chamorro, V. Klemm, M. de la Iglesia Valls, C. Pal, R. Siegwart, *"Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots"* (ICRA 2024) | [arXiv:2402.06143](https://arxiv.org/abs/2402.06143) | Single-step → multi-step height curriculum, anti-stall penalty (`r_stall`), slight L/R leg split for blind proprioceptive step reflex, high-friction sim-cheating warning, privileged height-scan ablation (Ascento 14 cm: `87.6%` vs `0.0%` w/o priv). |
| **RAIWAY** | K. Nam, J. Lee, D. Choi, J. Park, W. Kim et al., *"RAIWAY: A Large-Wheeled Bipedal Robot with Contact-Informed Blind Locomotion"* (Oct 2026) | [arXiv:2610.33172](https://arxiv.org/abs/2610.33172) | **Slope-surface forward speed tracking** $v_x'=\operatorname{sign}(v_x)\sqrt{v_x^2+v_z^2}$, kinematic wheel-slip penalty, 3-slot wheel-contact latent distilled via ROA (16 cm step: `70% → 100%`; 20° uphill / 40° downhill). |
| **Lee24** | J. Lee, M. Bjelonic, A. Reske, L. Wellhausen, T. Miki, M. Hutter, *"Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots"* (Science Robotics 2024) | [arXiv:2405.01792](https://arxiv.org/abs/2405.01792) | **Base-height tolerance deadzone** $\max(0, |h - h_{\text{des}}| - 0.05)$ (Eq. 18), 1st+2nd-order joint target smoothness (Eq. 21), soft joint limits (Eq. 22–23), non-wheel collision penalty (Eq. 24). |
| **ATRos** | J. Sun, H. Ji, Z. Qu, C. Wang, M. Zhang, *"ATRos: Learning Energy-Efficient Agile Locomotion for Wheeled-legged Robots"* (Oct 2025) | [arXiv:2510.09980](https://arxiv.org/abs/2510.09980) | Predictive Response Policy Network (PRPN) explicit vel + implicit latent; rolling on slopes/descent + hybrid legged-wheeled ascent on 13 cm stairs. |
| **FLORES** | Z. Song, J. Xu, C. Zheng, Y. Li, Z. Bi et al., *"A Reconfigured Wheel-Legged Robot for Enhanced Steering and Adaptability"* (Jul 2025 / v2 Apr 2026) | [arXiv:2507.22345](https://arxiv.org/abs/2507.22345) | HIMLoco + decoupled static/dynamic pose reward, light vertical velocity weight (`-0.1`), joint power regularization (`-5e-5`), MuJoCo fine-tuning for 15 cm stairs & slopes. |
| **DreamWaQ / HIMLoco** | I. Nahrendra et al. (ICRA 2023) & J. Long et al. (ICLR 2024) | [arXiv:2301.10602](https://arxiv.org/abs/2301.10602) / [arXiv:2312.11460](https://arxiv.org/abs/2312.11460) | Implicit terrain imagination from proprioceptive history + velocity & next-frame latent estimation. |
| **TransCurriculum** | P. Mishra, A. H. Raj, X. Xiao, D. Manocha, *"TransCurriculum: Multi-Dimensional Curriculum Learning for Fast & Stable Locomotion"* (Mar 2026) | [arXiv:2603.14156](https://arxiv.org/abs/2603.14156) | Joint `[cmd, DR, terrain]` multi-axis curriculum with small gradual DR expansion steps (cuts sim-to-real transfer loss `27% → 18%`, raises task success `70% → 90%`). |
| **RapidLoco** | G. B. Margolis, G. Yang, K. Paigwar, T. Chen, P. Agrawal, *"Rapid Locomotion via Reinforcement Learning"* (RSS 2022 / IJRR 2024) | [arXiv:2205.02824](https://arxiv.org/abs/2205.02824) | Grid Adaptive reward-gated expansion (Eq. 11): only expand neighboring difficulty cells when tracking rewards exceed threshold $\gamma$, avoiding infeasible simultaneous axis jumps. |
| **TACL / Rudin21** | R. Liu et al., *"Trajectory-Level Automatic Curriculum Learning..."* (Aug 2026); N. Rudin et al., *"Learning to Walk in Minutes"* (CoRL 2021) | [arXiv:2608.16164](https://arxiv.org/abs/2608.16164) / [arXiv:2109.11978](https://arxiv.org/abs/2109.11978) | Capability-matched task sampling focused on the frontier difficulty band + random wrap-back to mastered tasks to eliminate catastrophic forgetting. |

---

## 2. Physics Root-Cause Diagnosis of Current `v3.2.1` Code (`scene_generator_full.py` + `v3_springless/full_vehicle_env.py`)

Before proposing patches, inspecting the exact scene geometry and step equations reveals **five concrete structural conflicts** explaining every live bottleneck:

1. **Wheel-Radius Curb Wall Barrier (`steps`, `33.3%`):**
   - MC02's 6-inch tires have radius **`R = 0.075 m` (`75 mm`)**, while `steps` (`scene_generator_full.py` L163–203) includes `curb_55mm` (`0.73R`), `curb_65mm` (`0.87R`), **`curb_75mm` (`1.00R`)**, 3–4 tier pyramids (`90–120 mm`), and `35–45 mm` alternating single-wheel `asym_pad`s.
   - At `h >= 0.73R`, static wheel rolling hits a near-vertical contact normal (zero upward lift from wheel torque alone -> tires spin against the wall or kick backward). Yet `full_vehicle_env.py` currently has **no wheel-slip penalty**, **no opposite-velocity kickback penalty**, and **no stall penalty**!
2. **Discontinuous `z_terr` Step-Shock & Missing Height Deadzone (`steps` & `mixed`):**
   - `_support_terrain_height()` (L424–435) queries ONLY under torso `(x, y)` and `±0.20 m` lateral (zero forward lookahead). Right before a `65–75 mm` curb, `z_terr = 0`, so **pre-lifting or popping the body upward is penalized by both `h_err2` and `vz_w`**. One step later, `z_terr` jumps discontinuously by `+75 mm`, causing a sudden `h_err` spike.
   - Furthermore, `mixed` (`zone_idx == 4`) contains 4-tier stairs (`hybrid_stair`) and `35–60 mm` curbs (`mixed_lane_curb`), yet L827–829 still hits `mixed` with flat-ground `rp_w = 0.035` and `vz_w = 0.020`!
3. **Uniform Spawn Sampling Inside `steps` (27 Spawns) and `slopes` (40 Spawns):**
   - L583 picks `pts[rng.integers(0, len(pts))]` uniformly — dumping `75 mm` vertical walls (`1.0R`) and `18°` / `-5°` banked ramps at equal weight to `25 mm` curbs and `6°` ramps with zero per-spawn capability tracking.
4. **Slope `vx` vs `vz` Conflict & Torso-XY Height Parallax (`slopes`, `h_err ~ 3.0–3.5 cm`):**
   - Climbing an **`18°` slope** (`slope_18deg`) at `0.80 m/s` while keeping the chassis world-upright (`upright ≈ 1.0`) produces **`v_x_body = 0.761 m/s` AND `v_z_body = +0.247 m/s`**.
   - Line 856 (`-0.020 * lin_vel_b[:, 2]**2`) **penalizes smooth slope climbing** AND `vx_err2` under-credits slope-parallel speed!
   - Simultaneously, leaning the CoM `~0.10 m` forward ahead of the wheel contact patch (physically required by an inverted pendulum climbing `18°`!) puts torso-XY `z_terr` **`0.10 * tan(18°) = +3.25 cm` higher** than actual wheel ground contact — matching the observed `h_err = 2.98–3.57 cm` and pulling the legs into over-extension!
5. **Binary Step-Function `P2`-DR Shock at `Lv.1 → Lv.2` (`full_vehicle_env.py` L638–645 & L782):**
   - Crossing `curriculum_level == 2` instantaneously snaps `com_offset_rand` (`0 → ±1.8 cm`, `±2.82 N·m` constant tilt disturbance), `hip_zero_rand` (`0 → ±0.02 rad`), `push_impulse` (`1.0× → 2.3×`), AND `slopes` (`0% → 55%`) on a single update — directly triggering the `Lv.2 → Lv.1` demotion bounce at upd 131 (`#182`).

---

## 3. Group A — 100% `--resume`-Safe `v3.3` Hot-Patches (Zero Obs/Critic/Action Dim Change!)

> **Compatibility Guarantee:** Every patch below modifies **only** reward shaping, terrain-height reference, per-spawn sampling, and continuous DR scaling inside `v3_springless/full_vehicle_env.py` and `train_full_vehicle.py`. Actor input (`145D`), privileged critic input (`156D`), `RunningMeanStd` shapes, network weights, `GPUReplayBuffer`, and `ActorExportWrapper` remain **100% identical** — safe for `--resume` from the live `6M+` step RTX 4090 checkpoint!

### Patch A1 (Priority 1 — `steps` & `slopes`): Kinematic Wheel-Slip + Anti-Kickback Penalty
- **Paper Backing:** **CTBC** ([arXiv:2509.02986](https://arxiv.org/abs/2509.02986), Table II: `Wheel spin = -5.0`, `Opposite base vel = -40.0`, `Opposite wheel vel = -2.0`) + **RAIWAY** ([arXiv:2610.33172](https://arxiv.org/abs/2610.33172), Table II: `Foot Slip = -0.5`).
- **Exact `--resume`-Safe Formula (pure NumPy from existing `lin_vel_b`, `ang_vel_b`, `self.v[:, self.hv[4:]]`, `R=0.075 m`, half-track `b=0.20 m`):**
  ```python
  # Expected no-slip wheel rim velocity in body frame [left, right]
  v_exp_l = lin_vel_b[:, 0] - 0.20 * ang_vel_b[:, 2]
  v_exp_r = lin_vel_b[:, 0] + 0.20 * ang_vel_b[:, 2]
  v_rim = 0.075 * self.v[:, self.hv[4:]]  # [n, 2]
  slip_l = np.maximum(0.0, np.abs(v_rim[:, 0] - v_exp_l) - 0.18)
  slip_r = np.maximum(0.0, np.abs(v_rim[:, 1] - v_exp_r) - 0.18)
  wheel_slip_pen = 0.022 * np.minimum(slip_l + slip_r, 3.0)

  # Anti-kickback / anti-rollback when commanded to move forward/backward
  cmd_moving = np.abs(self.cmd[:, 0]) > 0.15
  opp_vel = np.where(cmd_moving, np.maximum(0.0, -np.sign(self.cmd[:, 0]) * lin_vel_b[:, 0]), 0.0)
  kickback_pen = 0.09 * np.minimum(opp_vel, 1.5)
  ```
- **Why High-ROI:** Stops useless tire spinning against `55–75 mm` vertical curb walls and prevents downhill rollback/kickback on `18°` ramps without constraining legitimate dynamic pops (thanks to the `0.18 m/s` deadband).

### Patch A2 (Priority 1 — `steps` & `mixed`): Forward-Lookahead Height Band + Obstruction-Triggered Climbing Relief
- **Paper Backing:** **Lee24** ([arXiv:2405.01792](https://arxiv.org/abs/2405.01792), Eq. 18: height tolerance deadzone), **CTBC** ([arXiv:2509.02986](https://arxiv.org/abs/2509.02986), §III-B3 & §III-C: conditional contact-triggered reward decoupling & Stage I leg-split freedom), **Chamorro24** ([arXiv:2402.06143](https://arxiv.org/abs/2402.06143), Table II: `r_stall` + non-linear decelerate-pop-climb freedom).
- **Exact `--resume`-Safe Formula (zero extra sensors — uses existing `self.terrain_grid` LUT!):**
  ```python
  # 1. Local forward terrain lookahead (+0.12 m ahead along body heading)
  yaw_c = quat_yaw(quat)
  xy_ahead = self.q[:, rq : rq + 2] + 0.12 * np.stack((np.cos(yaw_c), np.sin(yaw_c)), axis=1)
  z_ahead = self._terrain_height_approx(xy_ahead)
  step_ahead = np.maximum(0.0, z_ahead - z_terr)

  # 2. Smooth step-edge z_target + Lee24 height deadzone on steps/mixed/slopes
  is_step_or_mix = (self.zone_idx == 2) | (self.zone_idx == 4)
  z_terr_ref = np.where(is_step_or_mix, np.maximum(z_terr, 0.5 * (z_terr + z_ahead)), z_terr)
  z_target = self.z0 + self.cmd[:, 2] + z_terr_ref
  h_tol = np.where(is_step_or_mix, 0.035, np.where(self.zone_idx == 1, 0.025, 0.0))
  h_err_eff = np.maximum(0.0, np.abs(z - z_target) - h_tol)
  h_err2 = h_err_eff ** 2

  # 3. Proprioceptive/LUT curb-engagement detector (3-frame streak or immediate step wall)
  #    Track self.obstruct_streak (int32[n], reset=0): increments when blocked by step_ahead > 0.018 m
  blocked_now = is_step_or_mix & (self.cmd[:, 0] > 0.20) & (step_ahead > 0.018) & (lin_vel_b[:, 0] < 0.45 * self.cmd[:, 0])
  self.obstruct_streak = np.where(blocked_now, self.obstruct_streak + 1, 0)
  climbing = blocked_now | (self.obstruct_streak >= 2)

  # 4. Conditional climbing relief (CTBC decoupling + Chamorro24 anti-stall)
  rp_w = np.where(climbing, 0.010, np.where(is_step_or_mix, 0.018, 0.035))
  asym_w = np.where(climbing | (self.zone_idx == 2), 0.0, np.where(is_complex, 0.003, 0.020))
  climb_lift_bonus = np.where(climbing, 0.10 * np.clip(lin_vel_b[:, 2], 0.0, 0.50), 0.0)
  stall_pen = np.where((self.obstruct_streak >= 6) & (np.abs(lin_vel_b[:, 0]) < 0.08), 0.04, 0.0)
  ```
- **Why High-ROI:**
  - Removes the false `h_err2` & `vz_w` punishment when lifting/compressing over `45–75 mm` curbs.
  - Zeroes `asym_w` on `steps` & during curb engagement so MC02 can adopt the exact slight L/R leg-split stepping reflex discovered independently by **Chamorro24** and **CTBC Stage I**!
  - Relaxes `mixed` `rp_w` (`0.035 → 0.018`) to match `steps`.
  - **Note on `observe_privileged()`:** Keep `z_err` inside `observe_privileged()` computed from original `z_terr` (unchanged distribution for `--resume`!). Only update reward `z_target`!

### Patch A3 (Priority 1 — `slopes` & `mixed`): Slope-Aligned Speed & Slope-Residual `v_z` Penalty
- **Paper Backing:** **RAIWAY** ([arXiv:2610.33172](https://arxiv.org/abs/2610.33172), Table II: $v_x' = \operatorname{sign}(v_x)\sqrt{v_x^2 + v_z^2}$) + **FLORES** ([arXiv:2507.22345](https://arxiv.org/abs/2507.22345), Table I: light `v_z^2`).
- **Exact `--resume`-Safe Formula (2 extra LUT lookups -> `< 0.02 ms`):**
  ```python
  xy_fwd = self.q[:, rq : rq + 2] + 0.15 * np.stack((np.cos(yaw_c), np.sin(yaw_c)), axis=1)
  xy_bwd = self.q[:, rq : rq + 2] - 0.15 * np.stack((np.cos(yaw_c), np.sin(yaw_c)), axis=1)
  slope_grad_x = np.clip((self._terrain_height_approx(xy_fwd) - self._terrain_height_approx(xy_bwd)) / 0.30, -0.40, 0.40)

  # Slope-parallel forward velocity on slopes/mixed (RAIWAY Table II)
  is_slope_or_mix = (self.zone_idx == 1) | (self.zone_idx == 4)
  v_slope = (lin_vel_b[:, 0] + lin_vel_b[:, 2] * slope_grad_x) / np.sqrt(1.0 + slope_grad_x ** 2)
  vx_eff = np.where(is_slope_or_mix, v_slope, lin_vel_b[:, 0])
  vx_err2 = (vx_eff - self.cmd[:, 0]) ** 2

  # Slope-normal vertical velocity (damps bounce without punishing uphill/downhill climbing!)
  vz_normal = lin_vel_b[:, 2] - lin_vel_b[:, 0] * slope_grad_x
  vz_w = np.where(climbing, 0.0, np.where(is_step_or_mix, 0.006, 0.020))
  vz_pen = vz_w * (vz_normal ** 2)
  ```
- **Why High-ROI:** Completely eliminates the `18°` ramp upright-vs-climb penalty conflict (`0.247 m/s` vertical climb velocity now yields `vz_normal ≈ 0`), while `h_tol = 0.025 m` in Patch A2 absorbs the `~3 cm` CoM forward-lean parallax on `18°` slopes. Also zero `asym_w` automatically on banked/cambered slopes when `|zl - zr| > 0.015 m`!

### Patch A4 (Priority 2 — `steps` & `slopes` Sampling): Per-Spawn Capability-Frontier Sub-Curriculum
- **Paper Backing:** **Chamorro24** ([arXiv:2402.06143](https://arxiv.org/abs/2402.06143), §III-A3: single low step → high step/multi-step), **TACL** ([arXiv:2608.16164](https://arxiv.org/abs/2608.16164): capability-matched sampling around frontier difficulty), **TransCurriculum** ([arXiv:2603.14156](https://arxiv.org/abs/2603.14156), Eq. 6: per-bin EMA progress tracking).
- **Exact `--resume`-Safe Mechanism:**
  - Add `self.spawn_ema[zname] = np.full(len(pts), 0.5)` (`27` entries for `steps`, `40` for `slopes`, `21` for `mixed`) and store `self.spawn_pt_idx = np.zeros(self.n, dtype=np.int32)`.
  - On episode done (`full_vehicle_env.py` L886), update `self.spawn_ema[zname][sp_idx] = 0.92 * old + 0.08 * float(trunc[i])`.
  - When sampling a spawn point in `reset()`, replace uniform `rng.integers(0, len(pts))` with **frontier-weighted sampling**:
    ```python
    ema = self.spawn_ema[zname]
    # Focus mass on partially-solved frontier spawns (0.15 < ema < 0.85) + hard unsolved spawns,
    # while keeping >=20% retention on solved spawns to prevent forgetting:
    frontier = 4.0 * ema * (1.0 - ema)  # peaks at 1.0 when ema=0.5
    hard = 1.0 - ema
    w = 0.20 + 0.80 * frontier + 0.60 * hard
    p = w / w.sum()
    sp_idx = int(self.rng.choice(len(pts), p=p))
    ```
- **Why High-ROI:** On `steps`, once `24–45 mm` curbs hit `ema > 0.85`, sampling automatically concentrates on the exact failing `55–75 mm` curbs, pyramids, and `asym_pad`s (`ema ~ 0.1–0.5`) instead of wasting `50%+` of rollouts on already-mastered `25 mm` bumps, while keeping `>= 20%` mastered retention!

### Patch A5 (Priority 2 — Curriculum & DR): Continuous DR Ramp `dr_scale ∈ [0, 1]` + Anti-Ping-Pong Hysteresis
- **Paper Backing:** **TransCurriculum** ([arXiv:2603.14156](https://arxiv.org/abs/2603.14156), §III-A & Table IV: continuous multi-axis DR expansion cuts transfer loss `27% → 18%`), **RapidLoco** ([arXiv:2205.02824](https://arxiv.org/abs/2205.02824), §III-D: reward-gated gradual expansion), **Rudin21** ([arXiv:2109.11978](https://arxiv.org/abs/2109.11978)).
- **Exact `--resume`-Safe Mechanism:**
  - Replace binary `if curriculum_level >= 2:` DR jump (`full_vehicle_env.py` L638 & L782) with a continuous `self.dr_scale ∈ [0.0, 1.0]` persisted in checkpoints:
    - On `--resume` of our live Lv.3 run, initialize `dr_scale = 0.75` (matching current Lv.2/3 strength so there is **zero distribution shock**!). On a fresh run, start at `0.0` (Lv.0) → `0.15` (Lv.1).
    - Update smoothly every iteration in `train_full_vehicle.py`:
      - If `curriculum_level >= 2` and `recent_succ >= 0.72` and `recent_vx_err <= 0.30`: `dr_scale = min(1.0, dr_scale + 0.025)`
      - Else if `recent_succ < 0.42` (only when struggling): `dr_scale = max(0.25, dr_scale - 0.015)` (eases DR gently **without** demoting terrain level!).
    - Apply continuously: `com_offset = com_offset_rand * dr_scale`, `hip_zero = hip_zero_rand * dr_scale`, `push_lvl_s = 0.4 + 3.1 * dr_scale`.
  - **Terrain-level anti-ping-pong:** Raise `demote_cooldown` from `24 → 40` updates and lower `demote_thr` to `0.18` (only trigger terrain demotion on genuine collapse, letting continuous `dr_scale` + `zone_success_ema` absorb transient dips!).
  - **Optional Sim2Real Friction Perturbation (Lv.4 / `dr_scale > 0.85`):** Per **Chamorro24** §III-C & **CTBC** Table III, once `eval_success >= 85%`, perturb ground geom friction `m.geom_friction[ground_id, 0] ~ U(0.60, 1.25)` every 10 updates so the policy cannot over-rely on rigid-sim curb-edge grip!

### Patch A6 (Conditional Escalation ONLY if `steps` Plateaus `< 65%` After A1–A5): Annealed CTBC Feedforward Lift Pulse
- **Paper Backing:** **CTBC** ([arXiv:2509.02986](https://arxiv.org/abs/2509.02986), Eq. 2–4 & Table IV: `CTBC` `98%` vs `w/o feedforward` `92%` vs `w/o both` `8%` on 15 cm stairs).
- **Exact `--resume`-Safe Mechanism:** Only enable via `--ctbc-ff-amp 0.18 --ctbc-anneal-iters 80` if `steps` stalls below `65%` after 60+ updates with A1–A4. Upon `obstruct_streak >= 3` on `steps`, inject a brief `T = 0.36 s` symmetric or alternating hip-tuck pulse `k_ff(n) * A * (1 - cos(2π t / T))` into `a_exec[:, :4]` (linearly annealed `k_ff: 1.0 → 0.0` over `N_ann = 80` updates, completely `0.0` during eval and deployment!).

---

## 4. Group B — Structural Upgrades (For Future Fresh Run `v4`, NOT `--resume`-Safe)

| ID | Structural Upgrade | Paper Backing & Quantified Gain | Exact MC02 `v4` Implementation |
|---|---|---|---|
| **B1** | **Privileged Critic Local Terrain Elevation Grid (`35D`) + Wheel Contact Forces (`6D`) + Slip (`2D`)** | **Chamorro24** Table III: Ascento 14 cm step **`87.6%` vs `0.0%` w/o priv**; **CTBC** Table I (`77D` height + `6D` contact); **RAIWAY** Table III–IV: 16 cm step **`70% → 100%`**, rocky **`39% → 95%`**. | Append yaw-aligned `7×5` (`x ∈ [-0.3, +0.9] m, y ∈ [-0.4, +0.4] m`) elevation patch from `self.terrain_grid` relative to `z_terr` (zero raycasts!) + wheel slip & contact impulses to `observe_privileged()` (`156D → 199D` critic-only; actor stays blind `145D`!). |
| **B2** | **Explicit Contact-Informed / Wheel-Slip Estimator Targets (`HIMLocoWorldModel` + ROA)** | **RAIWAY** Eq. 2 & Eq. 8 (concurrent estimator predicting `[v_b, h, wheel_clearance, v_lat, wheel_slip]` + stop-grad ROA latent distillation from contact encoder). | Train `HIMLocoWorldModel` privileged head to explicitly estimate `[lin_vel_b, z_err, slope_grad_x, step_ahead, wheel_slip_L, wheel_slip_R]` from the `5`-frame proprioceptive history encoder. |
| **B3** | **Velocity-Damped Wheel Control (`Kd_wheel > 0`)** | Used by **100% of 2024–2026 stair-climbing wheel-legged papers**: **CTBC**, **Chamorro24**, **RAIWAY** (`Kd=2.5`), **ATRos**, **FLORES**, plus `Tron1-WF` (`Kd=0.8`) & `WLG` (`Kd=0.5`). | Replace open-loop wheel torque `4.2 * a_w` with `tau_w = Kd_w * (vel_scale * a_w - dq_w)` (`Kd_w = 0.25–0.5`, `vel_scale = 20–30 rad/s`, clipped to back-EMF curve) to prevent violent wheel spin-up during transient airborne rebound over step edges (`RAIWAY` Fig. 6 T3). |
| **B4** | **Optional Climbing Mode Indicator / Sparse MoE Actor** | **Chamorro24** Table III (Ascento 22 cm: `47.9% → 69.4%`, other terrains `62.5% → 97.7%`); **Adaptive Multi-Mode MoE** (2025/2026). | Add 1D terrain/climb command flag `b ∈ {0, 1}` OR 2-expert gated MoE actor head to eliminate rolling-vs-stepping gradient interference. |

---

## 5. Recommended Deployment Plan for `@neon-strategist` (Aligned With 90-Min Session Budget `#190`)

1. **Immediate Action (Session 1, currently `~08:49 → 09:37`):**
   - **Do NOT interrupt Session 1 right now** if `Eval #210` continues climbing monotonically (`359.8 → 385.8 → 394.9`, `steps 11% → 25% → 33.3%`). Let Session 1 finish cleanly through **`09:37`** to harvest maximum `v3.2.1` progress + full verified backup.
2. **Offline Consolidation (`¥0/h`, between Session 1 and Session 2):**
   - Apply **Bundle `v3.3` = Patches A1 + A2 + A3 + A4 + A5** cleanly to `v3_springless/full_vehicle_env.py` and `v3_springless/train_full_vehicle.py`, verify locally with `@verifier` (zero obs/critic dim change, `--resume` smoke test on Session 1 `checkpoint.pt` verifying `obs_dim=145`, `priv_dim=156`, zero NaNs, finite rewards on all 5 zones, `dr_scale` smoothly initialized to `0.75`).
   - Launch **Session 2 (`--resume` with `v3.3`, remaining daily budget `~150 min`)** targeting **`steps: 33% → 80%+`**, **`slopes: 75% → 95%+`**, **`eval_success >= 95%`**, **`eval_return >= 500`**!
3. **Conditional Mid-Session-2 Trigger:**
   - Only activate **Patch A6** (annealed CTBC feedforward lift pulse) if `steps` remains stuck `< 65%` after `60+` updates on `v3.3` with A1–A5 active.
   - Reserve **Group B (B1–B4)** for any future clean `v4` architecture run.
